# DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Spark (GB10)

<p align="center">
  <img src="assets/hero-spec-card.png" alt="DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark — TensorFold v1214-spark-rc2.9 specifications and verified benchmarks" width="100%" />
  <br />
  <sub><em>Live measurements on <code>2× NVIDIA DGX Spark</code> (GB10, <code>sm_121</code>) running TensorFold <strong><code>v1214-spark-rc2.9</code></strong> with unchanged frozen <code>2.56 bpw</code> Direct-FP8 MoE + <code>EXL3</code> dense weights, zero MoE pruning (<code>router top_p = 1.0</code>), and locked <code>2200 MHz</code> GPU clocks.</em></sub>
</p>

> [!TIP]
> **Live on HuggingFace (Zero Offline Rank-Cache Build):** Pre-quantized weights (`338` files, `178.28 GiB`) — including pre-built TP2 `rank-cache/` files, `dense-overlay/` (`model-vision.safetensors` + tokenizer/config), `tfpw/` (TensorFold Packed Weights) Direct-FP8 shards, `kit/`, `tables/`, and optional `adapters/` (`LiteTree-DSpark` + `sushi-dsv41-loop-v1`) — are live at [`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`](https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8). Download, verify `SHA256SUMS.txt` (`336/336` hashed payload files, excluding `manifest.json` and `SHA256SUMS.txt`), fetch external official Engram shards `47–48`, build [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold/releases/tag/v1214-spark-rc2.9) **`v1214-spark-rc2.9`** from source, and serve — **no offline rank-cache build required**.

High-throughput serving recipe, versioned certified environment manifest (`manifests/certified-v1214-spark-rc2.9.json`), and turnkey setup CLI (`doctor` / `plan` / `wizard` / `download-plan` / `fetch` / `build-engine` / `start` / `stop` / `status`) for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (**552B MoE**, asymmetric Causal Encoder-Decoder: `8B` active prefill / `16B` active decode, plus `189.1 GiB`/node NVMe-streamed external Engram lookup tables) on **two NVIDIA DGX Spark (GB10, `sm_121`, `128.00 GiB` Unified Memory Architecture [UMA] each, `256 GiB` cluster total)** over 200 GbE RoCEv2 (single- or dual-rail; all benchmarks use dual-rail).

> **Upfront `-FP8` naming disclosure:** The HuggingFace repository [`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`](https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8) is named `-FP8` because Blackwell (`sm_121`) Tensor Cores execute **Direct-FP8 (`E4M3`) compute** directly from custom quantized codebooks — it is **not** dense 8-bit FP8 weight storage (dense 8-bit FP8 requires `~514.1 GiB` for the `552B` MoE/dense parameters alone, or `~703.2 GiB` including the `189.12 GiB` external Engram tables, exceeding `256 GiB` cluster UMA). Cluster-wide active resident GPU weights total **`~169.0 GiB` across both Tensor Parallel 2 (TP2) ranks (`2 × ~84.5 GiB`/Spark)** covering **`~552B` cluster-wide resident parameters (`~276B`/Spark) = `~2.63 bpw` effective overall** (`169.0 × 2^30 × 8 / 552×10^9 = 2.630 bpw`): **37 Direct-FP8 MoE layers in `2.566 bpw` (`~2.56 bpw`) `TFQ3` (TensorFold 3-bit-class quantized codebook) + Meta FAIR E-Means** (`150.59 GiB` cluster / `75.29 GiB`/Spark across `504.12B` MoE parameters: `150.59 × 2^30 × 8 / 504.12×10^9 = 2.566 bpw`) paired with **`EXL3` dense/attention/head + `L20–L22` layers** (`~18.4 GiB` cluster / `~9.2 GiB`/Spark active resident GPU footprint loaded from `12.98 GiB`/Spark pre-built on-disk `rank-cache/` files, which also store container headers, index tables, alignment padding, and auxiliary/Multi-Token Prediction [MTP] metadata). Official `189.12 GiB`/node Engram N-gram lookup tables stay external on local NVMe.

- **`v1214-spark-rc2.9` Production Hardening (Default-OFF in Compiled Binary, Enabled by Default Here):** Bounded `128 KiB` DeepSeek Markup Language (DSML) stream hold fail-open (`TF_SERVER_DSML_HOLD_MAX_BYTES=131072`), route-safe `15 s` OpenAI empty-delta JSON Server-Sent Events (SSE) keepalives (`TF_SERVER_SSE_DATA_KEEPALIVE_S=15`), and a zero-allocation token-cycle repetition circuit breaker (`TF_DS_REP_GUARD=1`, tunable via `TF_DS_REP_GUARD_MIN_TOKENS=192` / `TF_DS_REP_GUARD_MIN_REPS=8`: `0` false positives across `1,463,456` archived tokens, `5/5` live catches in `1.84–4.29 s`, mandatory bypass on both grammar constraints and logit controls) — plus verified `0.0` logprob drift across `240K`-context prefill-cache and chunk-slab NVMe disk restores (isolated under test-only `TF_DS_DECODE_CACHE_COMMIT=0`; shipping recipe default remains `=1`; zero CUDA/kernel edits, `100%` bit-exact `T = 0` parity; full audit in Section 0).
- **Grammar-Aware MTP & 80-Register Direct-FP8 MoE (`rc2.8`):** Native full-vocabulary (`129,280`-token) constrained decoding (`json_object`, `json_schema`, `guided_regex`, `guided_choice`, `allowed_token_ids`, `logit_bias`, and TensorFold's custom `soareverix` weighted-choice prior object) and exact FP64 OpenAI `logprobs`, accelerated by rollbackable grammar-aware MTP speculation (**`2.65×`** `json_object` `bs=1` `45.71 → 120.95 tok/s` / **`1.83×`** `bs=4` `109.92 → 201.49 agg tok/s`, **`2.16×`** `json_schema` `bs=1`, **`2.48×`** `guided_regex` `bs=1`; **`50/50`** adversarial JSON/schema suite bit-exact, `1.82×` faster wall time) plus 80-register Direct-FP8 MoE gate/up kernels (`33.3% → 50.0%` GB10 occupancy, `18/18` paired A/B wins; Section 0a).
- **Cold Prefill, 2-GPU Vision Data Parallelism (`DP2`) & 3FS-Inspired Chunk-Slab Spill (`rc2.5`–`rc2.6`):** **`3,734–3,765 tok/s`** natural-corpus cold prefill (`32K–128K`; `1.70×` vs `EXL3 2.9 bpw` in matched `46.5K` ablation, saving **`22.8 GiB`** cluster RAM), **`17× 1080p` cold vision Time To First Token (TTFT) `23.5 → 14.3 s` (`−39.3%`)** via exact FP32 2-GPU Vision DP2 (`1.5 s` warm prefix-cache replay), and a lazily grown fixed-stride chunk-slab NVMe KV spill engine with ARMv9 hardware CRC32X + Podman-seccomp-safe raw Linux kernel AIO (**`14.4×`** faster boot recovery, `3.10×` faster write commits, `20 KiB` day-0 disk, safe `512 GiB` cap on `4 TB` Sparks).
- **Exact `128.00 GiB` UMA Closure & Disk Provisioning:** **`16.11 / 15.27 GiB`** (Rank 0 / Rank 1) clean idle `MemAvailable` at the shipping default **`4.19M`-token (`4,194,304` = `4 × 2^20`) Multi-Head Latent Attention (MLA) KV pool** (`3.48 GiB`/rank = `3,560 MiB` compressed planes) + **`3 GiB`/rank symmetric host-RAM prefix cache** with 2-GPU Vision DP2 active (`6.31` HW + `96.62` shared non-ViT CUDA [`84.50` weights + `3.48` `4.19M` KV pool + `5.20` arena + `3.44` runtime/graphs/MTP/staging] + `1.65` 32-layer Vision Transformer [ViT] on both ranks [`= 98.27 GiB` CUDA] + `7.31 / 8.15` OS/host [incl. `244 MiB` trimmed NCCL shmem] + `16.11 / 15.27` idle = `128.00 GiB` exact). Under active multi-agent traffic on this `4.19M` / `3 GiB` default (`634K + 470K + 171K + 145K` live contexts, full `3,066 / 3,072 MiB` RAM cache + `512 GiB` NVMe spill active), live `MemAvailable` holds at **`8.41 / 8.44 GiB`** (Rank 0 / Rank 1; `1.68×` the `5.0 GiB` safety floor). On the historical `1.57M` (`1,572,864` = `1.5 × 2^20`) KV pool / `4 GiB` RAM cache certification baseline (`96.11 GiB`/rank measured CUDA, **`18.03 / 17.06 GiB`** clean idle), the 17-suite `rc2.5` stress battery maintained **`11.51 / 11.00 GiB`** worst-case and the `73.2 min` `rc2.9` 4-agent soak maintained **`10.21 / 10.13 GiB`** post-soak steady-state `MemAvailable` (`10.31 GiB` observed on Rank 0 mid-soak at `431.7K` ctx; `>2.0×` the `5.0 GiB` safety floor); **`~407.1 GiB`/node** steady-state physical NVMe (`~814.2 GiB` cluster-wide, incl. `189.12 GiB` external Engram + `128.00 GiB` spill cap).
- **Zero MoE Pruning, Adaptive Looping & Turnkey CLI:** Lossless MoE routing (`router top_p = 1.0`), `batch=1 == batch=4` greedy parity, opt-in native `1214` 3-depth recurrence (`D = 1 / 2 / 3` & `@auto`), shell-agnostic `spark-setup` CLI (`doctor` with certified-baseline drift reporting, read-only `plan --json`, `wizard`, `download-plan`/`fetch`, turnkey Head→Worker `build-engine`, rollback-safe `start`, `stop`, and `status`; Podman default, Docker optional), and an Agent Install Skill (`skills/deploy-2x-spark/SKILL.md`).

---

## Quickstart (`2× DGX Spark`)

### Option A — Interactive CLI, Certified-Baseline `doctor` & `plan` (Recommended)

Prerequisite: passwordless SSH from Head Spark (Rank 0) to Worker Spark (Rank 1). Clone this repo on **Head Spark (Rank 0) only** — `spark-setup` manages Worker Spark (Rank 1) purely over SSH using shell-agnostic POSIX `/bin/sh` scripts (`bash`, `zsh`, and `fish` safe).

> **Stock DGX OS (Docker) vs Rootless Podman:** Rootless Podman (`4.9.3` certified) + NVIDIA Container Device Interface (CDI; note Podman `4.9.x` requires a `cdiVersion <= 0.6.0` CDI spec on disk or Podman `>= 5.0`) is our primary tested default. Stock DGX OS ships with Docker — choose Docker in `wizard` (or pass `./scripts/spark-setup wizard --runtime docker`), which persists into `scripts/config.env` for `build-engine`, `start`, and `stop` (ensure your user is in the `docker` group on both Sparks so `docker` runs without `sudo`).
>
> **Storage directory permission:** The default model root `/srv/models` must exist and be writable by your user on **both** Sparks (`sudo mkdir -p /srv/models` and `sudo chown` to your user), or select a user-writable `--model-root` during `wizard`. All `sh` code blocks below are comment-free and run verbatim in interactive `bash`, `zsh`, and `fish`.

1. **Clone the recipe on Head Spark (Rank 0):**
   ```sh
   git clone https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git
   cd DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks
   ```

2. **Run read-only 2-node preflight & certified-baseline drift check** (replace `user@198.51.100.11` with Worker Spark's SSH target; RFC 5737 example IP shown):
   ```sh
   ./scripts/spark-setup doctor --worker user@198.51.100.11
   ```

3. **Run the setup wizard and inspect the full read-only deployment plan** (writes `scripts/config.env` with recommended defaults & tradeoff notes; pass `plan --json` for machine-readable output):
   ```sh
   ./scripts/spark-setup wizard
   ./scripts/spark-setup plan
   ```

4. **Stage and verify both the `338`-file HF weight pack (`178.28 GiB`) AND the `189.12 GiB` official Engram shards (`47–48`) onto Head and Worker** (preview first with `--dry-run`; `--sync-worker` downloads both repos, verifies `SHA256SUMS.txt` `336/336`, wires Head Rank-0 symlinks, prepares Worker directories, and runs `rsync -aHL` + `--checksum` verification to Worker; alternatively run `./scripts/spark-setup download-plan` to print commands without executing):
   ```sh
   ./scripts/spark-setup fetch --dry-run --sync-worker
   ./scripts/spark-setup fetch --sync-worker
   ```

5. **Build the reproducible TensorFold container on Head (~5–10 min) AND automatically stream the identical image to Worker over SSH** (preview with `--dry-run`; pass `--local-only` to build Head only, or `--push-only` to stream an already-built Head image):
   ```sh
   ./scripts/spark-setup build-engine
   ```

6. **Launch and verify 2-node container + `/health` status** (`start` preflights image presence on both Sparks and rolls back automatically on failure; tear down later via `./scripts/spark-setup stop`):
   ```sh
   ./scripts/spark-setup start
   ./scripts/spark-setup status
   ```

> **Certified Environment & Release Manifest (`manifests/certified-v1214-spark-rc2.9.json`):** `manifests/latest.json` points to the strictly non-sensitive single source of truth for the release spec (`Gdetrane/TensorFold` `v1214-spark-rc2.9` commit `a4eb8a21a75fe58af2036e6d9a7822417cd2e003`, 12 audited `sm_121` fatbins, `338`-file / `336`-hashed HF pack, Engram shards `47–48`, serving defaults & tradeoff metadata) and the live-verified `2× DGX Spark` reference environment (`Ubuntu 24.04.5 LTS`, `DGX OS 7.6.0`, kernel `7.0.0-1025-nvidia`, NVIDIA driver `580.178.04`, CUDA `13.0`, rootless Podman `4.9.3` + NVIDIA Container Toolkit `1.20.1`, dual-rail 200 GbE RoCEv2 `MTU 4200` `GID 3`, headless `multi-user.target`, `2200 MHz` GPU clock cap, Python `3.12.3`). `spark-setup doctor` separates hard blockers (`FAIL`) from non-blocking baseline drift (`INFO`/`WARN`, emitted cleanly in both human output and `doctor --json` under `certified_baseline` and `drift`), including headless / GUI remediation (`sudo systemctl set-default multi-user.target && sudo systemctl isolate multi-user.target` over SSH/TTY), optional GB10 display-memory carveout reclaim (`~1.75 GiB` extra UMA on headless hosts; enabled via `./scripts/spark-setup wizard --enable-carveout`, previewed read-only via `plan --enable-carveout`, and checked via `doctor --require-carveout`, no reboot required), Podman `4.9.x` CDI `<= 0.6.0` compatibility, and pre-build image checks on both Sparks.
>
> **TensorFold Engine Pin & Optional Adapters:** `./scripts/spark-setup build-engine` compiles [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold) tag **`v1214-spark-rc2.9`** inside the container from open Zig `0.17.0` and CUDA `.cu` sources (`tools/dsv41-zig/build_spark_kernels.sh`), verifying `0` stack / `0` register spills across all **12** audited external `sm_121` CUDA fatbins (`engine/Containerfile` maps **11** `TF_DS_*_FATBIN` defaults because `TF_DS_DENSE3_FATBIN` selects `dsv41_dense3_v4.fatbin` [bundling v3+v4 decode] while `dsv41_dense3.fatbin` remains compiled and audited on disk for `TF_DS_DENSE_V4=0` fallback; `dsv41_tfq3.fatbin` holds all 68 Direct-FP8 entries including the 80-register gate/up kernels). When a Worker is configured, `build-engine` automatically streams the built image from Head to Worker (`podman save ... | ssh ... podman load`, or `docker` equivalent); `start` verifies the image exists on both Sparks before launching and rolls back launched ranks with container logs if Rank 0 fails, `/health` times out, or `SIGINT`/`SIGTERM` arrives.
>
> Default `./scripts/spark-setup start` (and `./scripts/start_1214.sh`) requires a readable `ENV_PROFILE` (`engine/env.direct-fp8-1214.example`, failing fast if missing/unreadable — do not edit the tracked `.example` file directly) and layers your overrides from `scripts/config.env` on top, including any additional `TF_*`, `NCCL_*`, or `MALLOC_*` keys (for example `TF_DS_DENSE_V3="0"` to disable dense EXL3 v3 decode, `TF_DS_R66_HEDGE="0"` to disable Keyed Gumbel Hedge drafting, `TF_DS_MARKOV_Q8="0"` to disable the INT8 Markov draft head, `TF_DS_TREE_SPEC="0"` to disable MVT tree speculation, or `TF_DS_ROUND_MS="..."` to override the per-batch-size decode latency curve in ms used by MVT tree budgeting). Out of the box, it enables all certified `rc2.4`–`rc2.9` runtime guards, grammar-aware MTP speculation, 80-register MoE gate/up kernels, 3FS-inspired chunk-slab NVMe KV spill, 2-GPU Vision DP2, Blackwell `sm_121` Programmatic Dependent Launch (PDL) & persisting-L2 kernels, UMA reclaim, **Keyed Gumbel Hedge**, the **INT8 Tensor-Core Markov Head**, and Marginal Value Theory (MVT) tree speculation at `40L` depth (`D = 1`) — even without optional HF `adapters/` (see [Sane Defaults & Parameter Tradeoffs](#sane-defaults--parameter-tradeoffs-v1214-spark-rc29) below for every individual flag and bit-exact `=0` fallback). On `4 TB` DGX Sparks, set `NVME_SPILL_GIB="512"` and `SPILL_MIN_FREE_GIB="100"` in `scripts/config.env` (or pass `./scripts/spark-setup wizard --spill-gib 512 --spill-min-free-gib 100` / `./scripts/spark-setup start --spill-gib 512 --spill-min-free-gib 100`) for multi-day KV retention (lazy `20 KiB` day-0 disk; `NVME_SPILL_GIB > 128` requires `TF_DS_SPILL_CHUNK_ENGINE=1` and is rejected otherwise; setting `NVME_SPILL_GIB="0"` cleanly disables NVMe spill and removes all spill mounts and residual spill env vars).
>
> To also enable the optional **`LiteTree-DSpark`** tree rescorer (`adapters/litetree_dspark_v1.bin` in the HF pack; `457.7 KiB`, `+3.2%` geomean / up to `+12.4%` decode speedup at `T > 0`), set one line in `scripts/config.env` before `fetch --sync-worker` / `start` (or pass `--litetree-path` to `wizard`; `fetch --sync-worker` automatically `rsync`s configured optional adapters to the **same host path on both Sparks**, and leaves optional post-sync pruning of Head's `88.28 GiB` Rank-1-only files to the operator; both `spark-setup start` and `scripts/start_1214.sh` bind-mount the adapter read-only into both containers):
>
> ```ini
> LITETREE_PATH="/srv/models/dsv41-1214-hf-pack/adapters/litetree_dspark_v1.bin"
> ```

### Smoke-Test the Running Server

Once `./scripts/spark-setup start` reports healthy on port `8888` (defaults to `HOST=127.0.0.1` in `scripts/config.env.example`; keep behind your private LAN/VPN if binding `0.0.0.0`), query the OpenAI-compatible API. Because this recipe always mounts a `0600` `API_KEY_FILE` (`$HOME/.local/state/dsv41-1214/api-key`, auto-generated on first `start`), **all `/v1/*`, `/tokenize`, and `/metrics` routes require `Authorization: Bearer <KEY>`** (or `x-api-key: <KEY>` for `/v1/messages`; `HTTP 401` otherwise), while `GET /health` remains unauthenticated (`{"status":"ok"}`). `reasoning_effort` supports `"none"` (thinking OFF), `"low"`, `"high"`, and `"max"`.

The snippets below pass the bearer header to `curl` over stdin (`curl -K -`, keeping the key out of process `argv`) and run verbatim in interactive `bash`, `zsh`, and `fish`:

1. Health check (unauthenticated):
   ```sh
   curl -sf http://127.0.0.1:8888/health
   ```

2. Unconstrained chat completion (reads bearer key from `API_KEY_FILE`):
   ```sh
   sh -c 'KEY="$(cat "${API_KEY_FILE:-$HOME/.local/state/dsv41-1214/api-key}")"; printf "header = \"Authorization: Bearer %s\"\n" "$KEY" | curl -sf -K - http://127.0.0.1:8888/v1/chat/completions -H "Content-Type: application/json" -d "$1"' sh '{
     "model": "DeepSeek-V4.1-Flash-1214",
     "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C23."}],
     "reasoning_effort": "low",
     "temperature": 0.7,
     "max_tokens": 2048
   }'
   ```

3. Structured JSON Schema + OpenAI `logprobs` (accelerated by `rc2.8` grammar-aware MTP):
   ```sh
   sh -c 'KEY="$(cat "${API_KEY_FILE:-$HOME/.local/state/dsv41-1214/api-key}")"; printf "header = \"Authorization: Bearer %s\"\n" "$KEY" | curl -sf -K - http://127.0.0.1:8888/v1/chat/completions -H "Content-Type: application/json" -d "$1"' sh '{
     "model": "DeepSeek-V4.1-Flash-1214",
     "messages": [{"role": "user", "content": "Return the capital and ISO-2 code of Czechia."}],
     "reasoning_effort": "none",
     "response_format": {
       "type": "json_schema",
       "json_schema": {
         "name": "country_info",
         "strict": true,
         "schema": {
           "type": "object",
           "properties": {"capital": {"type": "string"}, "iso2": {"type": "string"}},
           "required": ["capital", "iso2"],
           "additionalProperties": false
         }
       }
     },
     "logprobs": true,
     "top_logprobs": 5,
     "temperature": 0,
     "max_tokens": 256
   }'
   ```

*(For opt-in adaptive `@auto` or per-request `"loop_depth": 2` / `3` recurrence, see [Adaptive Looping (`D = 1 / 2 / 3` & `@auto`)](#adaptive-looping-d--1--2--3--auto) below.)*

### Option B — Agent Install Skill (`Claude Code` / `Codex` / Agent-Skills-Compatible Agents)

From the cloned repo root, install [`skills/deploy-2x-spark/SKILL.md`](skills/deploy-2x-spark/SKILL.md) so your coding agent runs read-only `doctor` and `plan` diagnostics first and prompts for explicit confirmation before mutating host settings (works verbatim in `bash`, `zsh`, and `fish`; replace `~/.agents/skills/` with `~/.claude/skills/` for Claude Code):

```sh
mkdir -p ~/.agents/skills/deploy-2x-spark
cp skills/deploy-2x-spark/SKILL.md ~/.agents/skills/deploy-2x-spark/SKILL.md
```

Then paste this prompt into your agent:

```text
Use the deploy-2x-spark skill (skills/deploy-2x-spark/SKILL.md) in this repo to run
`./scripts/spark-setup doctor --json` and `./scripts/spark-setup plan --json` first (read-only),
explain any blockers or certified-baseline drift, and then walk me through
`./scripts/spark-setup wizard`, `download-plan`/`fetch`, `build-engine`, and `start` on my two
DGX Sparks. Ask before changing any host clocks, GUI services, SSH keys, or network settings.
```

---

## Verified Benchmarks (`2× DGX Spark GB10`, Dual-Rail 200 GbE, `2200 MHz` GPU Clock Cap `-lgc 0,2200`)

All throughput, memory, and quantization metrics below are measured live on `2× DGX Spark GB10` over **dual-rail 200 GbE RoCEv2** running TensorFold with **lossless MoE routing (`router top_p = 1.0`)**, **vision enabled**, native sparse attention, and a **`2200 MHz` GPU clock cap (`nvidia-smi -lgc 0,2200`)** on both nodes. Different benchmark tiers (`v1214-spark-rc2.9` DSML streaming/SSE/repetition hardening & `240K` KV fidelity certification vs `v1214-spark-rc2.8` grammar-aware MTP & 80-register Direct-FP8 MoE certification vs `v1214-spark-rc2.7` constrained-decoding/`logprobs`/ABI certification vs `v1214-spark-rc2.6` chunk-slab storage benchmarks vs `v1214-spark-rc2.5` matched `reps=3` A/B compute certification vs `v1214-spark-rc2.4` UMA/hardening verification vs `v1214-spark-rc2.3` direct unbuffered SSE `read1(4096)` micro-benchmarks vs `v1214-spark-rc2.1` `512`-tok `T = 0.7` sweeps vs linear-MTP weight ablations) are kept strictly separated.

### 0. What's New in `v1214-spark-rc2.9` (DSML Streaming Hold-Cap, Route-Safe OpenAI SSE Keepalive & Repetition Circuit Breaker)

Drop-in host/server hardening release on top of `v1214-spark-rc2.8` (**zero changes** to CUDA `.cu` kernels, fatbins, HuggingFace weights, or static UMA footprint [`18.03 / 17.06 GiB` clean idle on the `1.57M` KV pool / `4 GiB` RAM cache certification baseline carried forward from `rc2.5`; raising the recipe default to `4.19M` KV pool / `3 GiB` RAM cache shifts clean idle to `16.11 / 15.27 GiB` with zero kernel/weight changes]; all 3 new toggles default to `0`/OFF in the compiled binary for bit-exact `rc2.8` fallback and are enabled by default in this recipe). Verified live on `2× DGX Spark` (`GB10 sm_121`, locked `2200 MHz` clocks):

| Verification Gate (`v1214-spark-rc2.9`) | Baseline (`v1214-spark-rc2.8` / `rc2.9` Guards OFF) | **`v1214-spark-rc2.9` Live Verified (`rc2.9` Guards ON, `1.57M` / `4 GiB` Cert Baseline)** | Verified Delta & Honest Notes |
|---|---:|---:|---|
| **Default-OFF Bit-Exact Parity (all 3 `rc2.9` flags `0` vs `rc2.8`)** | `rc2.8` goldens (`10/10` parity up to `204.8K`, `50/50` adversarial JSON schema, `24/24` `logprobs`, `75/75` top-1) | **`10/10` parity, `50/50` adversarial JSON schema (`max_tokens=2048`), `24/24` `logprobs` (`0.0` FP64 err), `75/75` top-1** | `100%` bit-exact fallback when all 3 flags are `0`; legacy `: ping\n\n` SSE comment fires at `25.06 s` with `0` JSON keepalives |
| **Bounded DSML Hold-Cap (`TF_SERVER_DSML_HOLD_MAX_BYTES=131072`)** | Unclosed `<｜DSML｜` block holds stream indefinitely until `max_tokens` or client idle timeout | **Valid nested DSML `tool_calls` intact (`0` leaked tags); stress test (`4,096 B` cap) tripped fail-open at `4,099 B` (`20.7 s`, `28.2 s` before EOF)** | Closes all indefinite DSML parser hold paths (unclosed `<think>` + tool opener, buffering visible prose behind an unclosed tool tag, nested DSML block buffering, and frozen pending-hold buffer) with strict `> N`-byte UTF-8-safe single-block fail-open (`128 KiB` accommodates large agentic file edits; stress test flushed the held buffer and streamed all `10,519 B` total valid UTF-8 cleanly through EOF) and unit-tested recovery for subsequent valid DSML blocks |
| **Route-Safe OpenAI SSE Keepalive (`TF_SERVER_SSE_DATA_KEEPALIVE_S=15`)** | `: ping\n\n` SSE comment at `25 s` (ignored by strict OpenAI/agent-harness stream idle timers) | **`3` valid empty-delta JSON chunks at `[15.02, 30.02, 45.02] s`** (`181.3K` prefill); **`9` mid-hold `2.0 s` heartbeats** (under `KEEPALIVE_S=2` stress override) | Zero parse errors, zero trailing frames after `[DONE]`; strictly scoped to `/v1/chat/completions` (`/v1/completions` & `/v1/responses` keep `: ping\n\n`, `/v1/messages` keeps Anthropic `event: ping`, `0` leaked chat chunks) |
| **Token-Cycle Repetition Guard (`TF_DS_REP_GUARD=1`, cycle period `p ∈ [1..64]` tok)** | Runaway `</<bash>` / `</br>` loops burn `max_tokens` (`30+ min` at `128K` cap) | **`0` FPs across `1,463,456` archived real tokens (`951` outputs); `5/5` live catches at exact `192` tok (`1.84–4.29 s`)** | Zero allocations, inspects committed accepted tokens only, terminates cleanly with OpenAI-compatible `finish_reason="length"` (distinguishable from normal `max_tokens` via `completion_tokens < max_tokens` and Rank 0 `[tensorfold] rep_guard triggered` log). Automatic grammar/logit-control bypass preserves **`50/50` exact adversarial JSON-schema suite (`max_tokens=2048`, `0` trips, `37.77 s`)** and `[0]*120` constrained JSON (`0` trips, `0` logit-mask failures). Live `bs=4` isolation cuts the looping slot in `3.53 s` while `3/3` healthy peer streams stay bit-exact |
| **Throughput & Recipe-Default Parity (`reps=3`, `2200 MHz`, optional `LiteTree-DSpark` ON [inactive at `T=0`])** | `rc2.8` / same-binary `rc2.9` guards OFF:<br>`M=1` (`bs=1, draft=false`): `46.32 / 46.39 tok/s`<br>`bs=4 draft=true` (unconstrained mixed prose/code, `T=0`, `thinking=off`, `256` tok) agg: `138.00 / 137.98 tok/s` | **`10/10` exact parity** · **`M=1` `46.28 tok/s`** (`−0.09%` / `−0.24%`) · **`bs=4 draft=true` agg `136.69 tok/s`** (`34.2`/stream, `−0.95%` / `−0.93%`) | All `8` `bs=1` decode step-latency (`ms/round`) medians (`M=1`, JSON-prompt `draft=false/true`, prose, code, `json_object`, `json_schema`, `guided_regex`) stay flat within `−0.89%..+0.47%` (`bs=4` `−0.93%` falls within unmatched-salt variance — distinct per-run cache-busting prefix salts slightly change `T=0` draft-acceptance rates even on zero CUDA edits); 50-prompt adversarial JSON/schema suite (`max_tokens=2048`): `37.77 s` vs `37.67 s` (`rc2.8`) |
| **`240K`-Context KV & Chunk-Slab NVMe Disk-Restore Fidelity (`thinking=off`, `T=0`)** | Fresh `239.8K` (base prefix) / `241.7K` (`239.6K` cached + `~2.1K` uncached tail) prefill (`256` tok, `top_logprobs=5`) | **`0.0` logprob drift (`256/256` exact tok, `1,280/1,280` top-5 per comparison)** across prefill-only cache restore (`TF_DS_DECODE_CACHE_COMMIT=0`), chunk-slab NVMe disk restore, `TF_DS_INDEX_SCORE_U32=0/1` (sparse-indexer score sort key), and active `draft=true` vs `false` | Confirms `0` drift across cold 3FS-inspired chunk-slab NVMe disk restore (`239,616` tokens restored from disk, `0` CRC errors), `TF_DS_INDEX_SCORE_U32`, and `240K` KV/indexer paths (test-only `DECODE_CACHE_COMMIT=0` isolates cache/disk restore cleanly from decode-commit BF16 GEMM rounding; shipping default remains `=1`; `thinking=off` keeps `draft=true` active under `logprobs`) |
| **Live 4-Agent Multi-Turn Soak (`effort=high`, `40L` [`D=1`], `1` lead + `3` parallel subagents; `1.57M` / `4 GiB` cert baseline)** | `rc2.8` multi-agent coding/audit harness soak stalled on an unguarded child token loop (`5,400 s` timeout) | **`232/232` natural `finish=stop` turns** · peak **`505.3K`** single-stream live context · **`51.41M`** prompt tok (`98.18%` cache hit) · **`454.3K`** out tok (`72.1%` MTP accept) | `73.2 min` concurrent 4-agent coding/audit harness soak (3 parallel read-only subagents + lead synthesis) writing `199 KiB` of verified codebase audit reports (`458` exact `file:line` citations) with **`0` `TF_DS_REP_GUARD` false positives, `0` DSML hold stalls, `0` HTTP 4xx/5xx, `0` CRCs/OOMs, `0` orphaned subagents**, and **`10.21 / 10.13 GiB`** post-soak steady-state `MemAvailable` on the `1.57M` / `4 GiB` certification baseline (Rank 0 / Rank 1; `10.31 GiB` observed on Rank 0 mid-soak at `431.7K` ctx; `9.58 / 10.73 W` idle GPU board power via `nvidia-smi`; at the updated `4.19M` / `3 GiB` shipping default, clean idle is `16.11 / 15.27 GiB` and live loaded `MemAvailable` holds at `8.41 / 8.44 GiB` under active `634K + 470K + 171K + 145K` multi-agent traffic with full `3 GiB` RAM cache + `512 GiB` NVMe spill) |

### 0a. Carried-Forward `v1214-spark-rc2.8` (Grammar-Aware MTP Speculative Decoding & 80-Register Direct-FP8 MoE Decode Kernels)

Drop-in engine release on top of `v1214-spark-rc2.7` (**zero changes** to HuggingFace weights, static UMA allocations [`18.03 / 17.06 GiB` clean idle on the `1.57M` KV pool baseline carried forward from `rc2.5`; default-ON `rc2.8` measured `18.1–18.3 / 17.6–17.7 GiB` idle at boot within live host OS page-cache variance], or `rc2.6` 3FS chunk-slab NVMe spill defaults; all three new flags default to OFF in the compiled binary with `66/66` byte-identical baseline Direct-FP8 CUDA SASS + `2` new opt-in kernels = `68` entries in `dsv41_tfq3.fatbin`). Verified live on `2× DGX Spark` (`GB10 sm_121`, locked `2200 MHz` clocks, `LiteTree-DSpark` ON; `%` deltas and ratios computed from unrounded medians). Rows 1–3 measure the **combined default-ON `v1214-spark-rc2.8` stack** (`TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`, `TF_DS_TFQ3_FP8_GU_OPT=1`; `reps=3` medians at `T = 0`, `thinking=off`, `max_tokens=1024`, same weights & clocks) vs `v1214-spark-rc2.7`; Row 4 measures the 50-prompt adversarial JSON-schema suite (`bs=1` sequential, `n=1` full pass across all `5` buckets incl. `10` thinking+schema prompts, `T=0`, `max_tokens=2048`) on the same default-ON `rc2.8` server (`draft=false` vs `draft=true`); Row 5 isolates `TF_DS_TFQ3_FP8_GU_OPT=1`:

| Workload / Verification (`v1214-spark-rc2.8`) | Baseline (`v1214-spark-rc2.7` / Control) | **`v1214-spark-rc2.8` Live Verified** | Verified Delta & Honest Notes |
|---|---:|---:|---|
| **Constrained `json_object` (`bs=1` / `bs=4` agg, `T=0`, `thinking=off`)** | `45.71` / `109.92 tok/s` (`27.5`/stream; `rc2.7` single-token fallback) | **`120.95`** / **`201.49 tok/s`** (`50.4`/stream) | **`2.65×`** (`bs=1`, draft accept rate `93.4%`, in-engine mask `p99 = 0.202 ms` at `draft=true`; separate paired `draft=false` `json_object` rerun [`n=8`, `max_tokens=256`] `p50 = 0.029 ms` / **`p99 = 0.358 ms`**, `< 0.50 ms` PASS) / **`1.83×`** (`bs=4`); `3/3` reps valid (all `bs=1` & `bs=4` streams), `draft=true == draft=false` bit-exact. *(Baseline `bs=4` `109.92` & `110.98` sit below `guided_regex`'s `139.14` because `json_object`/`json_schema` outputs have uneven completion lengths across the 4 streams, causing batch-tail straggling once shorter streams finish.)* |
| **Constrained `json_schema` (`bs=1` / `bs=4` agg, `T=0`, `thinking=off`)** | `45.71` / `110.98 tok/s` (`27.7`/stream; `rc2.7` single-token fallback) | **`98.82`** / **`173.97 tok/s`** (`43.5`/stream) | **`2.16×`** (`bs=1`, draft accept rate `84.6%`, `p99` mask `0.198 ms`) / **`1.57×`** (`bs=4`); `3/3` reps valid (all `bs=1` & `bs=4` streams), `draft=true == draft=false` bit-exact; `nsys` GPU profile of a `226`-tok `json_schema` reply cuts wall time **`5.185 → 2.328 s` (`2.23×`)**, decode rounds **`225 → 54` (`4.17×`)**, and kernel launches **`279,225 → 73,332` (`3.81×`)** |
| **Constrained `guided_regex` (`bs=1` / `bs=4` agg, `T=0`, `thinking=off`)** | `45.69` / `139.14 tok/s` (`34.8`/stream; `rc2.7` single-token fallback) | **`113.20`** / **`199.41 tok/s`** (`49.9`/stream) | **`2.48×`** (`bs=1`, draft accept rate `88.6%`, `p99` mask `0.080 ms`) / **`1.43×`** (`bs=4`); `3/3` reps valid (all `bs=1` & `bs=4` streams), `draft=true == draft=false` bit-exact; `TF_DS_GRAMMAR_SPEC_PRUNE=1` prunes grammar-invalid candidate tokens during draft-head expansion (`PRUNE=0` retains `99.3%` of the 6-cell weighted composite speedup, while `PRUNE=1` adds `+4.17%` on tight `guided_regex bs=1`, all `3/3` reps faster) |
| **Adversarial 50-Prompt JSON / Schema Suite (`bs=1` sequential, `n=1` pass, `5` buckets × `10`: chatty JSON, thinking + schema, strict nested, escaping/unicode, regex/choice; `max_tokens=2048`, `T=0`)** | `68.50 s` total wall (same default-ON `rc2.8` server, `draft=false`, `50/50` valid) | **`37.67 s` total wall (`draft=true`, `50/50` valid, `50/50` bit-exact)** | **`1.82×` faster end-to-end** (draft accept rate `76.6%`, `2,005 / 2,619` drafted accepted, `0` dead-ends, `0` `\uXXXX` escape-bypass hacks; `GU_OPT=0` cross-arm check gave identical `1.82×`, `69.23 → 38.06 s`) |
| **Isolated 80-Reg Direct-FP8 MoE Gate/Up (`TF_DS_TFQ3_FP8_GU_OPT=1`, `LiteTree-DSpark` ON)** | Same-binary `GU_OPT=0` (`6` unconstrained workloads × `3` matched-salt reps [identical per-rep cache-busting prefix salt], `max_tokens=256–512`, `T=0` & `0.7`): `M=1` (`bs=1, draft=false`) `45.989`, `bs=4` (`draft=true`) `135.560` (`33.9`/stream)<br>`rc2.7` baseline: `M=1` `45.852`, unconstrained JSON-prompt `bs=1 draft=false` `45.927`, `bs=4` (`draft=true`) `135.260` (`33.8`/stream) | **Matched-salt `GU_OPT=1`: `M=1` `46.300`, `bs=4` `137.223`** (`34.3`/stream)<br>**Default-ON `rc2.8`: `M=1` `46.317`, JSON-prompt `draft=false` `46.381`, `bs=4` `138.004`** (`34.5`/stream) | **`6/6` workload medians** (`+0.44%` to `+1.23%`: `M=1` `+0.68%`, JSON-prompt `draft=false` `+0.61%`, `bs=1` prose `+0.57%`, `bs=1` code `+0.63%`, `bs=1` JSON-prompt `draft=true` `+0.44%`, `bs=4` `+1.23%`; one-sided `p = 0.0156`) & **`18/18` paired trials** (one-sided exact sign test `p = 3.8×10^-6`, two-sided `7.6×10^-6`) vs same-binary `GU_OPT=0`; default-ON `rc2.8` vs `rc2.7`: `+1.01%` `M=1`, `+0.99%` JSON-prompt `draft=false`, `+2.03%` `bs=4`. Drops registers **`128 → 80`** (`33.3% → 50.0%` GB10 SM occupancy, `0` spills; `2,172/2,172` standalone cases bit-exact vs 128-reg baseline [`0` mismatched bytes] & verified against an independent serial FP64 reference), trims gate/up kernel duration **`−2.85%`/call (`bs=1`) to `−6.23%`/call (`bs=4`, where gate/up is `~33%` of decode GPU time, matching the `~1–2%` end-to-end gain)**, and sustains **`197–211 GB/s`** at pure `M=1` (`88–94%` of GB10's `~225 GB/s` practical LPDDR5X ceiling, measured `216–226 GB/s`). *(With `GRAMMAR_SPEC=1, PRUNE=1, GU_OPT=0` alone, `bs=4` structured decode ran `191.1 / 161.4 / 194.8 agg tok/s` [`±9–13 tok/s` run-to-run straggler spread], vs `201.5 / 174.0 / 199.4` in Rows 1–3 above with `GU_OPT=1` active.)* Must match identically on both ranks (TP2 startup digest) |
| **Lossless Parity, Constrained Edge Safety & Deterministic Intelligence** | `v1214-spark-rc2.7` (`40/45` offline-graded fixed regression subset; `10/10` multi-depth/long-ctx parity; `75/75` top-1 vs `rc2.6`) | **`10/10` parity (`40L/52L/64L`, `bs=4`, up to `204.8K`)** · **`40/45` (`88.9%`) intel (`45/45` exact match)** | `100%` bit-exact `T=0` token outputs up to `204.8K` context (`16.11 / 15.38 GiB` UMA, `0` chunk-slab NVMe spill CRC errors); `75/75` exact top-1 vs `rc2.6`; `4/4` thinking-boundary & `6/6` grammar-edge (incl. `soareverix` & seeded `T=0.7` `json_schema`) bit-exact; `12/12` fail-closed truncation (`HTTP 500`) & `5/5` accepting-state `logit_bias` cases terminate at exact `max_tokens` with zero overshoot; mixed `bs=4` (`json_schema` + `regex` + `2` unconstrained) `4/4` exact with `1,024`-tok prefix reuse (`0` cache poisoning); `23/23` live OpenAI `logprobs` checks (`24/24` incl. FP64 `0.0`-err full-logit verification; `logprobs=true` + `thinking=on` intentionally keeps `draft=false` to guarantee `0.0`-err forced-`</think>` budget-override `logprobs`); fixed `45`-item deterministic (`T=0`, `40L`, `bs=4`, default thinking enabled — distinct from Table 4's `T=0.7` slices) reasoning/coding regression suite (`15` AIME 2024/2025, `15` GPQA Diamond, `15` LiveCodeBench v6; `125,548` tok at **`140.4 agg tok/s`**, `35.1`/stream): **`40/45` (`15/15` math, `13/15` science, `12/15` coding)** matching `rc2.7` on **`45/45` pass/fail verdicts and `45/45` exact per-item token counts** |

### Historical Release Certifications (`v1214-spark-rc2.3` – `rc2.7`, Carried Forward)

All optimizations and verification gates from `v1214-spark-rc2.3` through `v1214-spark-rc2.7` remain active by default in `v1214-spark-rc2.9` (expand any section below for the full matched-control benchmark tables):

<details>
<summary><strong>0b. Carried-Forward <code>v1214-spark-rc2.7</code> — Native Full-Vocabulary Constrained Decoding, OpenAI <code>logprobs</code> &amp; Default-OFF Patch/Trace ABI</strong></summary>

Drop-in engine release on top of `v1214-spark-rc2.6` (**zero changes** to CUDA compute kernels, `rc2.6` 3FS chunk-slab NVMe spill defaults, static GPU/host allocations [`18.03 / 17.06 GiB` clean idle UMA on the `1.57M` KV pool baseline carried forward from `rc2.5`; per-request grammar automata add negligible ephemeral host memory], or HuggingFace weights). Verified live on `2× DGX Spark` (`GB10 sm_121`, locked `2200 MHz` clocks):

| Verification Gate (`v1214-spark-rc2.7`) | Baseline (`v1214-spark-rc2.6` / Unconstrained) | **`v1214-spark-rc2.7` Live Verified** | Verified Delta & Honest Notes |
|---|---:|---:|---|
| **Unconstrained Parity (`TF_DS_WSP_*` unset & zero-delta `noop.wsp`)** | `v1214-spark-rc2.6` (`5` `bs=1` `draft=true` probes [`40–160` tok, `n=1`]: `4` greedy `T=0` [`96`-tok code `118.8`, `160`-tok math-think `105.1`, `40`-tok prose `66.6`, `96`-tok general `55.6`] + `1` seeded `T=1.0` [`96`-tok `58.2 tok/s`] + `75` single-step full-vocab prompts) | **`rc2.7` (`TF_DS_WSP_*` unset) vs `rc2.6`:** **`5/5` bit-exact** (`113.7 / 107.1 / 66.6 / 55.6 / 58.8 tok/s`, **5-probe mean ratio `0.9972×`** [`−0.28%`]; 4-greedy mean `0.9939×`) + **`75/75` exact top-1 match**; **`rc2.7` `noop.wsp` vs `TF_DS_WSP_*` unset:** **`0.0` max abs diff** across all `75 × 129,280 = 9,696,000` FP32 logits | Zero regression (within short-window `n=1` jitter on unchanged compute kernels) when constrained decoding and optional Weight-Space Patching (`WSPP0001` checksummed binary weight-patch / `WSPT0001` bounded Rank-0 activation/routing trace) hooks are unused; API telemetry field `logit_mask_ms` omitted on unconstrained responses; live `2× Spark` tests verify `noop.wsp` + bounded Rank 0 `WSPT0001` trace capture while non-zero `WSPP0001` patch mutation, checksum validation, shared-expert slot-`384` protection, and record layout are covered by unit tests in [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold/blob/v1214-spark-rc2.9/scripts/wsp/patch_format.py) ([`wsp.zig`](https://github.com/Gdetrane/TensorFold/blob/v1214-spark-rc2.9/zig/src/families/dsv41/wsp.zig)); `3FS` chunk-slab NVMe spill verified on a `16,216`-tok prompt (`4.566 s` cold → `0.327 s` warm RAM [`15,872` cached, `14.0×`]; cross-restart NVMe spill restore Time To First Token [TTFT] `0.514 s` [`8.9×`], `0` CRC errors) |
| **OpenAI `logprobs` & API Contract (`top_logprobs` `1..20`)** | Unsupported (`HTTP 400`) | **`24/24` PASS (`0.0` exact FP64 error)** | Exact IEEE-754 `log_softmax` match (`0.0` max error vs host FP64 reference over identical FP32 logits) across `11` API/accuracy/hook checks (`/v1/chat/completions`, SSE, `/v1/completions`, `allowed_token_ids`, `logit_bias`), `5` `draft=true == draft=false` parity checks (active MTP on `logprobs`; safe single-token fallback parity on `json_object`, `guided_regex`, `logit_bias`, and TensorFold's `soareverix` weighted-choice prior object — upgraded to true multi-token constrained MTP speculation in `rc2.8`), `1` fail-closed incomplete-JSON check (`max_tokens=1`), and `7` negative `HTTP 400` validation checks |
| **Full-Vocab Mask Latency (`129,280` tokens, `json_object`, `bs=1`, `40L`, `T=0`, `draft=false`, `thinking=off`, `max_tokens=256`, `n=8` paired)** | `21.877 ms` TPOT (`p50`, single-token `draft=false` decode ≈ `45.7 tok/s`) | **`p50 = 0.030 ms` / `p99 = 0.371 ms`** in-engine mask (`max = 0.375 ms`; constrained Time Per Output Token [TPOT] `p50 = 21.959 ms`) | **`+0.074 ms` (`p50`) / `+0.179 ms` (`max` across `n=8` pairs)** of per-pair TPOT deltas `(constrained_i − unconstrained_i)` (diff of group medians `21.959 − 21.877 = +0.082 ms`; `< 0.50 ms` target). In `rc2.7`, constrained requests fell back internally to single-token decode (`~45.7 tok/s` at `bs=1`) even when server drafting was on; `rc2.8` replaces that fallback with grammar-aware MTP speculation (see Table 0a above) |
| **Adversarial JSON / Schema Suite (`5` buckets × `10` prompts: chatty JSON, thinking + schema, strict nested, escaping/unicode, regex/choice)** | Unsupported (`HTTP 400`) | **`49/50 @ 1024` tok · `50/50 (100%) @ 2048` tok** | `0` mid-generation dead-ends and `0` `\uXXXX` escape-bypass hacks (JSON pushdown automaton [`JsonPda`] masks impossible escape prefixes and bounds consecutive structural whitespace). Masking activates cleanly after `</think>` (`10/10` on thinking + schema). The 1 miss at `1024` tok hit `max_tokens` on a verbose valid JSON prefix (fail-closed `HTTP 500` on non-streaming; `stream=true` emits an in-stream SSE `error` payload and closes) and completed in `1,235` tok at `2048` |
| **Live Full-Vocab Verifier-Guided Decoding (`6×6` Sudoku, `n=35` paired, `T=0.7`, exact two-sided McNemar)** | `0/35` `K=1` LM-only (`35/35` failed on invalid/unformatted first moves); `0/35` separate HTTP-only best-of-5 (`K=5`) text-sample reranking baseline without logit masking (`35/35` ran out of legal moves when all 5 samples started with prose preamble); **`14/35` (`40.0%`)** standalone legal-move rollout verifier (random tie-breaks) | **`10/35` (`28.6%`) solved** (`0/35` preamble-starved, **`0/851` illegal moves** enforced by `allowed_token_ids`) | Functional enforcement & latency check: external verifier steers legal moves per turn via `allowed_token_ids` + `logit_bias` (`in-engine mask p99 = 0.074 ms`, cheaper than `json_object` PDA masking), eliminating prose-preamble starvation (`35/35 → 0/35`, `p = 5.82e-11`), lifting solves over both `0/35` unguided baselines (`p = 0.00195`), and showing no statistically significant difference vs the `14/35` standalone rollout verifier (`p = 0.45`, solving `6` puzzles the verifier missed) |

</details>

<details>
<summary><strong>1. Carried-Forward <code>v1214-spark-rc2.6</code> — DeepSeek 3FS-Inspired Chunk-Slab NVMe KV Spill Backend &amp; Kernel AIO</strong></summary>

Pure storage-backend upgrade within NVMe Spill v2 (the engine's compressed Multi-Head Latent Attention [MLA] disk-spill tier; **zero changes** to CUDA kernels, attention/MoE/quantization/loop/sampling compute paths, or HuggingFace weights). Verified across **6 live `2× DGX Spark` configurations** (`rc2.5` legacy, `rc2.6 CHUNK_ENGINE=0`, `128 GiB Full`, `128 GiB AIO=0`, `128 GiB COMPACT=0`, and `512 GiB Full`) at locked `2200 MHz` clocks with **`108/108` (`6` configs × `[2 base + 8 warm + 8 cold]`, `0` mismatches)** `T = 0` SHA-256 bit-exact parity after `drop_caches=3`. Rows 1–3 and 6 measure standalone single-node NVMe storage benchmarks (`chunk-spill-bench`); Rows 4–5 measure live `2× DGX Spark` 552B TP2 serving (ratios computed from unrounded medians):

| Workload / Verification (`v1214-spark-rc2.6`) | Legacy POSIX (`rc2.5` bin / `rc2.6 CHUNK_ENGINE=0`) | **`v1214-spark-rc2.6` Chunk-Slab + AIO** | Verified Delta & Honest Notes |
|---|---:|---:|---|
| **Standalone Cold `O_DIRECT` Restore (`336K`: `656` blocks [`285.1 MiB`] + `13.8 MiB` `small.slab` aux state = `298.9 MiB`, 2 counterbalanced rounds × 7 = `14` restores/arm, excl. HTTP/GPU replay)** | `80.40 ms` (`3.63 GiB/s`, bare-metal 4-thread `pread`) | **`40.69 ms` bare-metal (`≈7.17 GiB/s`)** / **`44.50 ms` Podman (`≈6.56 GiB/s`)** | **`1.98×` bare-metal / `1.81×` default Podman seccomp** (both vs bare-metal legacy POSIX; `aio_active=true`, `0` `pread` fallbacks; `90K`: `25.92 → 13.73 ms` [`1.89×`] / `17.06 ms` [`1.52×`]; `45K`: `15.31 → 10.69 ms` [`1.43×`] / `10.38 ms` [`1.47×`, within `0.3 ms` NVMe variance]; `8 GiB` single-writer durable write populate across `128` `fdatasync` checkpoints: `115.5 → 43.5 s` [`2.66×`]) |
| **Standalone Boot Recovery (`reps=5` medians; `100K` blocks / `1,000` prefix checkpoints)** | `936.0 ms` med (`p95 1,724 ms`, `162.7 MiB` RSS, warm dcache) | **`65.1 ms` med (`p95 88.1 ms`, `141.4 MiB` RSS, cold `meta.ckpt` via `POSIX_FADV_DONTNEED`)** | **`14.4×` faster recovery, `−13.1%` process RSS**; at `128 GiB` block-slab scale (`262K` blocks / `1,024` checkpoints): **`191.5 ms`** (`356.1 MiB` RSS); at `512 GiB` block-slab scale (`1,048,576` [`1.05M`] `512 KiB` block slots / `4,096` sparse checkpoints): **`988.3 ms`** (`1.09 GiB` RSS/rank, full in-memory prefix-trie rebuild) |
| **Standalone Steady Churn (`16 GiB` cap, `4` readers, `60 s`)** | `p50 / p99`: `155.94 / 172.17 ms` write commit (`383` commits = `6.4/s`) | **`p50 / p99`: `50.24 / 61.93 ms` (`1,093` commits = `18.2/s`)** | **`3.10×` faster write commits / `2.85×` commit throughput**; non-blocking foreground spill-enqueue latency `p99 = 1.94 ms` (`0` foreground disk-I/O stalls) |
| **Live `2× Spark` 552B TP2 `90K` Engine Restore-Wait (`89,088` cached tok, `n=2` `90K` cold restores, `drop_caches=3`, excl. GPU tail replay/HTTP)** | `24.76 ms` (`rc2.5` bin) / `25.49 ms` (`rc2.6 CHUNK_ENGINE=0`) | **`21.94 ms` (`128 GiB`) / `21.51 ms` (`512 GiB`)** | **`−11.4%` (`128 GiB`) to `−13.1%` (`512 GiB`)** (`21.13 ms` / `−14.7%` with `COMPACT=0` at `128 GiB`); stripping AIO (`AIO=0` at `128 GiB`) regresses to `25.88 ms` (`+18.0%` vs `21.94 ms`, `+4.5%` slower than legacy). Smaller live ratio (`1.13×` vs standalone Podman `1.52×`) reflects live TP2 rank barrier + host-to-device copy overhead. Total live cold HTTP TTFT at `8K/45K/90K` (`~198–512`-tok uncached tails) was `293/316/454 ms` (`512 GiB`) vs `295/321/458 ms` (`rc2.5`), so NVMe restore is `~4.7%` of `90K` cold TTFT (GPU tail prefill + HTTP takes `~432 ms`); cf. Table 1a's `1,113 ms` legacy cold-restart end-to-end TTFT at `18.3K` (includes post-restart warmup + longer tail prefill) |
| **Live `2× Spark` Matched Decode, `bs=4` Contended ITL & UMA (same prompts across all 6 configs)** | `rc2.5` / `rc2.6 OFF` (stochastic `T=1.0`, `top_p=0.95`, `top_k=20`, `256` tok, `reps=2` med):<br>`bs1/bs4`: `66.6/135.8` & `71.0/137.7 tok/s`<br>`bs=4` worst max ITL (`45K` spill / `32K` prefill joiner): `436.3/450.4` & `439.1/459.2 ms`<br>Post-run UMA: `17.18 / 16.41 GiB` | **`bs1/bs4`: `71.1 / 137.3 tok/s`** (`512 GiB`)<br>**`bs=4` ITL: `445.3 / 462.0 ms`** (`<500 ms` PASS)<br>**Post-run UMA: `17.13 / 16.36 GiB`** | Zero decode/UMA regression (`rc2.6` OFF vs ON matches within `0.1 tok/s` at `bs=1` [`71.0` vs `71.1`] and within `~1.0%` at `bs=4` [`137.7` vs `136.3` `128 GiB` / `137.3` `512 GiB`]; `AIO=0` `66.4/136.1`, `COMPACT=0` `68.7/136.4` — the `66.4–71.1` `bs=1` spread across the 6 configs reflects normal stochastic `T=1.0` draft-acceptance variance across `reps=2` on identical compute paths). Contended Inter-Token Latency (ITL) PASS (`< 500 ms` SLA, `+7–12 ms` vs legacy POSIX on a heavier `45K` cold-spill + `32K` prefill suite than Table 1a's `16K`/`32K` check; `128 GiB` ITL `444.6 / 457.7 ms`). Continuous `250 ms` UMA watchdog stayed `>= 17.10 / 16.34 GiB` at light spill occupancy (full `512 GiB` occupancy draws `~1.09 GiB`/rank RSS, leaving `~10 GiB` even under Table 1a's worst-case stress). `TF_DS_SPILL_GIB` caps **combined** `blocks.slab + small.slab` physical stride bytes (`+15.06%` block-stride padding stays *inside* the cap; `20 KiB` day-0 disk) |
| **Standalone Adversarial Fault-Injection Torture (`0` failures)** | — | **100% PASS (`0` silent corruptions / `0` UAF / `0` panics)** | `200/200` WAL cuts/bit-flips, `2/2` compaction crash cuts, `2/2` raw payload corruptions caught by ARM64 hardware CRC32X, `256/256` 50%-fragmented compaction survivors (`640 MiB` reclaimed), `20,640` stalled pinned reads, `50/50` abrupt crash/restart boundary cycles (in-harness ungraceful store close/reopen around `fdatasync`) |

</details>

<details>
<summary><strong>1a. Carried-Forward <code>v1214-spark-rc2.5</code> — Blackwell <code>sm_121</code>, Algorithmic &amp; 2-GPU Vision DP2 Speedups</strong></summary>

Measured live on `2× DGX Spark` (`1M` ctx, `1.5M` KV pool, `4 GiB` RAM prefix cache, `128 GiB` NVMe Spill v2, locked `2200 MHz` GPU clocks, matched-salt [shared per-rep cache-busting prefix salt] `reps=3` medians comparing the same `v1214-spark-rc2.5` binary with **18 `rc2.5` flags OFF** [all carried-forward `rc2.4`, `1M`, Vision, Keyed Gumbel Hedge, INT8 Markov, and `LiteTree-DSpark` flags remain ON] vs **all 18 `rc2.5` flags ON**; `17/17` functional/stress suites PASS and `4/4` `T = 0` golden SHA-256 outputs bit-exact across `rc2.4`, 18-flags-OFF, and all-18-ON; decode `%` deltas are computed from unrounded medians and report aggregate `tok/s`):

| Workload / Suite (`v1214-spark-rc2.5`, `reps=3` med) | 18 `rc2.5` Flags OFF (`rc2.4`-equiv.) | **`v1214-spark-rc2.5` (18 Flags ON)** | Verified Delta (ON vs OFF) |
|---|---:|---:|---|
| **`17× 1080p` Cold Vision TTFT** (`bs=1`, 8-bit PNGs, `16,509` prompt tok, `cached=0`) | `23,465 ms` (`23.5 s`) | **`14,250 ms` (`14.3 s`)** | **`−9,215 ms` (`−39.3%`, `1.65×` faster)** via 2-GPU Vision DP2 + async prep |
| **`17× 1080p` Warm Vision Replay** (`bs=1`, `15,872` cached tok) | `1,539.2 ms` | `1,547.6 ms` | `+8.4 ms` (`+0.5%`, parity) |
| **Cold Prefill `128K`** (`~142.9K` natural-corpus tok, `cached=0`) | `3,633.8 tok/s` (`39,315 ms`) | **`3,734.3 tok/s` (`38,257 ms`)** | **`+2.77%` (`−1,058 ms`)** *(natural corpus; see Table 2 note for `131K` synthetic NIAH)* |
| **Cold Prefill `46.5K`** (`~51.9K` prompt tok, `cached=0`) | `3,691.9 tok/s` (`14,065 ms`) | **`3,763.6 tok/s` (`13,811 ms`)** | **`+1.94%` (`−254 ms`)** |
| **Cold Prefill `32K`** (`~36.6K` prompt tok, `cached=0`) | `3,697.0 tok/s` (`9,914 ms`) | **`3,764.9 tok/s` (`9,727 ms`)** | **`+1.84%` (`−187 ms`)** |
| **Cold Prefill `8K`** (`~9.1K` prompt tok, `cached=0`) | `3,418.7 tok/s` (`2,676 ms`) | **`3,478.8 tok/s` (`2,630 ms`)** | **`+1.76%` (`−46 ms`)** |
| **Cold Prefill `2K`** (`~2.3K` prompt tok, `cached=0`) | `2,762.7 tok/s` (`836.1 ms`) | `2,732.3 tok/s` (`844.6 ms`) | `−1.10%` (`+8.5 ms`; `+0.97%` vs `rc2.4` binary `2,706.0 tok/s`) |
| **Warm Prefix Cache TTFT** (`bs=1`: `32K` [`36,604` tot / `36,352` cached, `252`-tok tail] / `8K` [`9,154` tot / `8,704` cached, `450`-tok tail]) | `317.8 ms` / `329.4 ms` | **`277.8 ms` / `320.0 ms`** | **`−40.0 ms` (`−12.6%`)** / **`−9.4 ms` (`−2.9%`)** |
| **Long-Context Decode** (`9` cells: `1K / 32K / 128K` × `bs=1/2/4`, `T=0.7`, `thinking=off`, `max_tokens=256`, agg `tok/s`) | `1K`: `73.9 / 90.8 / 112.3`<br>`32K`: `70.3 / 92.7 / 111.5`<br>`128K`: `63.6 / 86.1 / 108.0` | **`1K`: `74.4 / 91.6 / 110.5`**<br>**`32K`: `73.8 / 95.3 / 115.3`**<br>**`128K`: `65.1 / 88.8 / 111.1`** | **`+2.15%` mean / `+2.71%` med** (`8/9` pos; `32K +2.71%..+5.07%`, `128K +2.38%..+3.10%`) |
| **Looped-Depth Decode** (`8` cells: `40L / 52L / 64L / @auto` × `bs=1/4`, `T=0.0`, `thinking=on`, `max_tokens=320`, agg `tok/s`) | `40L`: `82.8 / 138.8` · `52L`: `66.0 / 105.1`<br>`64L`: `53.0 / 80.6` · `@auto`: `68.5 / 111.9` | **`40L`: `83.1 / 138.3` · `52L`: `66.8 / 106.2`**<br>**`64L`: `55.2 / 82.5` · `@auto`: `69.7 / 114.9`** | **`+1.63%` mean / `+1.42%` med** (`7/8` pos; `64L +4.13%/+2.30%`, `@auto +1.74%/+2.67%`, `52L +1.11%/+1.05%`) |
| **Short-Context Decode** (`14` cells: `<1K` prose/code/struct × `T=0/0.7/1.0` × `bs=1/2/4`, `thinking=off`, `max_tokens=300–400`, agg `tok/s`) | `code T=0.7 bs=4`: `148.1`<br>`prose T=0.7 bs=2`: `102.2` | **`code T=0.7 bs=4`: `149.9`**<br>**`prose T=0.7 bs=2`: `103.5`** | **`+0.21%` mean / `+0.33%` med** (`9/14` positive) |
| **Copy-Edit Prediction** (`4` cells: OpenAI predicted outputs with/without prediction × `bs=1/4`, `T=0.0`, `thinking=off`, `max_tokens=900`, agg `tok/s`) | `without pred`: `183.2 / 184.1`<br>`with pred`: `187.5 / 188.9` | **`without pred`: `183.7 / 188.3`**<br>**`with pred`: `188.4 / 188.5`** | **`+0.70%` mean / `+0.37%` med** (`3/4` positive; exact poison-resistant parity) |
| **Contended `bs=4` Interleave ITL** (`16K` / `32K` cold joiner, `< 500 ms`) | `394.8 / 388.9 ms` worst max | **`397.4 / 399.2 ms` worst max** | **PASS** (`>100 ms` below `500 ms` SLA) |
| **NVMe Spill v2 (legacy POSIX end-to-end HTTP TTFT, `18.3K` tok: cold seed → RAM → cold disk restore + tail prefill)** | `5,455 → 326 → 1,093 ms` | **`5,383 → 306 → 1,113 ms`** | Seed `−72 ms`, RAM `−20 ms`, Disk `+20 ms` (`+1.8%`, `4.84×` vs cold prefill, `17,920` tok restored; see Section 1 for `rc2.6` chunk-slab + AIO backend) |
| **Idle / Worst-Case Stress `MemAvailable`** (Rank 0 / Rank 1; `5.0 GiB` safety floor) | `17.91 / 18.71 GiB` idle<br>`11.74 / 12.49 GiB` peak | **`18.03 / 17.06 GiB` idle**<br>**`11.51 / 11.00 GiB` peak** | **PASS** (**`2.2×` the `5.0 GiB` floor, `+6.0 GiB` headroom**; Rank 1 `−1.65 GiB` holds replicated 32-layer ViT tower for 2-GPU DP2) |
| **Correctness & Lossless Parity** (`17/17` suites) | `13/13` online + `4/4` spill PASS | **`13/13` online + `4/4` spill PASS** | **`4/4` `T = 0` golden SHA-256 bit-exact**, `bs=1 == bs=4`, Anthropic, `4× 36.2K` KV slab needle recall `4/4` |

</details>

<details>
<summary><strong>1b. Carried-Forward <code>v1214-spark-rc2.4</code> — Live UMA Reclaim &amp; Agentic/I/O Hardening</strong></summary>

Measured live on `2× DGX Spark` (`1M` ctx, `1.5M` KV pool, `4 GiB` RAM prefix cache, `128 GiB` NVMe Spill v2, locked `2200 MHz` GPU clocks, 100% `T = 0` golden SHA-256 parity and `bs=1 == bs=4` batch invariance):

| Capability / Measurement (`v1214-spark-rc2.4`) | `rc2.3` / OFF Baseline | **`v1214-spark-rc2.4` Verified** | Delta / Invariant Notes |
|---|---:|---:|---|
| **Clean idle `MemAvailable`** (Rank 0 / Rank 1) | `16.32 / 17.15 GiB` *(same-bin OFF)* | **`17.95 / 18.77 GiB`** | **`+1.63 / +1.62 GiB`** (`+3.25 GiB` cluster); `/dev/zero` NCCL shmem `1,353.4 → 234.0 MiB`/Spark |
| **Post-stress `MemAvailable`** (after multi-workload suite incl. `4× 36.2K` + `128K` prefill) | `11.87 / 13.22 GiB` *(`rc2.3`)* | **`14.39 / 15.09 GiB`** | **`+2.52 / +1.87 GiB`** (`+4.39 GiB` cluster); Rank 0 64M arenas `1,603 → 165 MiB`, Rank 1 `[heap]` `2,257 → 420 MiB` |
| **Peak `128K` cold-prefill `MemAvailable` & bandwidth** (`cached_tokens=0`) | `16.18 / 16.86 GiB` | **`17.80 / 18.46 GiB`** | **`+1.62 / +1.60 GiB`** headroom; same-binary cold prefill delta `−0.07%` (`8K`) to `−0.64%` (`32K`), `−0.36%` (`128K`) |
| **Contended `bs=4` prefill interleave ITL** (`16K` / `32K` cold joiner, `< 500 ms` target) | `399.1 / 391.6 ms` | **`390.2 / 385.4 ms`** | Median max ITL under `1024 / 50 ms`; `4/4` exact needle recall on `4× 36.2K` (`~145K` active KV) |
| **`tool_choice="none"` prefix cache** (`TF_SERVER_KEEP_NONE_TOOLS=1`) | `0` cached (OpenAI) / `5` tok (Anthropic) | **`1,536` cached (sync & SSE)** / **`291` tok (`== auto`)** | `0` tool calls emitted on `tool_choice="none"`; fixes 100% KV cache bust on OpenAI & Anthropic |
| **Nested DSML tool-call parser** (`TF_SERVER_DSML_NESTED=1`) | Truncated (`91/144` chars) | **`144/144` spaced & `150/150` unspaced exact** | Balanced depth tracking across `<｜DSML｜tool_calls>` & `<｜DSML｜function_calls>`, 100% sync == SSE parity |
| **Pre-image text snapshot on image swap** (`TF_DS_PREIMAGE_MARK=1`, `2,461`-tok prompt) | `0` cached (`red → blue`) | **`1,024` cached tokens** | Reuses grid-aligned pre-image text prefix with `0` cross-image KV leakage (`red/blue/red` exact) |
| **Engram Linux AIO deadline** (`TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000`) | Unbounded wait / immediate `-EAGAIN` fail | **30s monotonic deadline + reap-retry** | `6/6` fault-injection unit tests, use-after-free-safe slot abandonment on stall, `0%` steady-state overhead |

</details>

<details>
<summary><strong>1c. Carried-Forward <code>v1214-spark-rc2.3</code> — Direct <code>read1(4096)</code> Hardware Micro-Benchmarks</strong></summary>

Measured live on `2× DGX Spark` with unbuffered single-syscall `read1(4096)` SSE streaming (`1M` ctx, `1.5M` KV pool, `4 GiB` RAM prefix cache, `128 GiB` NVMe Spill v2, zero weight changes). Decode rows below run **`T = 0` greedy** with `TF_DS_TREE_SPEC=1` + `TF_DS_TREE_TEMP_ONLY=1` (greedy linear MTP drafting; opt-in `LiteTree-DSpark` is inactive at `T = 0`):

| Measurement (`v1214-spark-rc2.3`, direct `read1(4096)`) | Verified Live Result | Comparison / Invariant Notes |
|---|---:|---|
| Steady-state decode (`bs=1`, `8.5K` structured ledger prompt, `1,400`-tok gen, `T=0`, `reasoning_effort="low"`, `n=3` med) | **`115.4 tok/s`** (`40L`) / **`88.0 tok/s`** (`52L`) | Unrounded `115.38` / `87.98 tok/s` vs prior release `112.50` / `89.93 tok/s` (`+2.6%` / `−2.2%`, within MTP variance) |
| **`4× 290.6K`-tok concurrent streams** (`max_tokens=131,072` each, `T=0`, `reasoning_effort="none"`) | **`99.90%` Turn-2 cache reuse (`290,304` tok), `0` drops** | `4/4` HTTP `200`, `0.81–2.46 s` Turn-2 warm-cache TTFT. `TF_DS_SLAB_INIT_HEADROOM=16384` cuts `bs=4` idle output-headroom lockup **8×** (`33.33% → 4.17%`), preventing the `107.3%` pool overflow of full upfront reserves; mid-decode grow (`16K → 16.9K`) and overlapping `DtoD` left-shifts verified bit-exact at `T = 0` |
| **Adaptive `@auto` — routine Python turn** (`91`-tok prompt, `55` think + `457` code, `bs=1`, `T=0`, `reasoning_effort="low"`, `n=1` spot check) | **`109.7 tok/s`** (**`+29.2%`**) | Stays at fast `40L` (`109.72 tok/s`) vs `always-52L auto` (`84.89 tok/s` with `TF_DS_LOOP_THINK_ONLY=0`, `TF_DS_LOOP_MIN_THINK_TOKENS=0`); bit-exact `40L` greedy output |
| **Adaptive `@auto` — deep coding turn** (`214`-tok prompt, `1,088` think + `512` visible code, `bs=1`, `T=0`, `reasoning_effort="high"`, `n=1` spot check) | **`103.3 tok/s`** visible (**`+28.7%`**) / **`82.3 tok/s`** overall (**`+3.7%`**) | Runs `40L` for think tokens `0..127`, escalates to `52L` at token `128` (`74.71 tok/s` in `<think>`), and downshifts to `40L` after `</think>` for visible post-`</think>` emission (`103.32 tok/s` vs `always-52L auto` `80.29 tok/s` visible [`+28.7%`] and explicit `52L` `80.20 tok/s` visible [`+28.8%`]; overall `82.30 tok/s` vs `79.35` / `79.38 tok/s` [`+3.7%`], with one `~76 ms` `</think>` burst overlap). `TF_DS_LOOP_AUTO_ONLY=1` keeps explicit `D=2`/`D=3` invariant |
| **Mixed-depth `bs=4` parity — Run A (non-escalating)** (`40L` + `52L` + `@auto` routine + `@auto` `effort=none`) | **`4/4` bit-exact `bs=4 == bs=1` (`T = 0`)** | Verified with `TF_DS_TREE_SPEC=1` + `TF_DS_DECODE_CACHE_COMMIT=1` (`0` cache poisoning) |
| **Mixed-depth `bs=4` parity — Run B (token-`128` escalation + cache isolation)** (`40L` + `52L` + `@auto` `effort=high` + `@auto` `effort=none`) | **`4/4` bit-exact (`T=0, draft=false`); `5,120`-tok prompt-only reuse** | Exact `bs=4 == bs=1` under `T=0, draft=false`. Under `draft=true`, batch-dependent speculative window width shifts the round crossing token `128` by `1–4` tokens, which can cause benign output trajectory divergence at the transition while keeping pure `40L`/`52L` prefix caches 100% isolated (`0` cache poisoning): follow-up `52L` probe after a hybrid `5,610`-tok prompt + `768`-tok think `@auto` turn reuses `5,120` prompt-only cached tokens (`0` decode-checkpoint leakage) |
| **Contended `bs=4` prefill interleave** (`1024 / 50 ms`, `3× 240`-tok `40L` decodes + `12,227`-tok prefill, `n=2`, `666` intervals) | **Worst overlap `p95` `386.7 ms` · Abs max `422.5 ms` (`0/666 >= 500 ms`)** | Prefill mean `2,583.1 tok/s`; worst-stream full `p95 = 363.2 ms`, worst-stream overlap `p95 = 386.7 ms`, `77.5 ms` headroom below `500 ms`. *Fallback:* drop to `512 / 100 ms` if heavy `bs=4` `D=2`/`D=3` or `>12.2K` prefills breach `500 ms` |
| **Multi-turn Vision + KV Prefix Warm Replay** (`17× 1080p` frames, `TF_DS_VISION_PREP_CACHE=1`, `256 MiB` LRU, `n=3` med) | **`22.5 s` → `3.20 s` → `1.49 s`** *(end-to-end turn wall-clock med)* | Combines KV prefix reuse (`15,360` / `16,384` cached tokens) + Rank 0 ViT patch-prep LRU (no isolated `TF_DS_VISION_PREP_CACHE=0` control in this row): Turn 1 cold (`15.5K` tok) → Turn 2 (`15.4K` hit) → Turn 3 (`16.4K` hit) |
| **UMA headroom (`128.00 GiB` exact closure per Spark, pre-DP2 `rc2.3`)** | **`16.23 / 17.43 GiB`** idle → **`8.31 / 9.65 GiB`** peak stress | Idle (pre-allocation before on-demand `4 GiB` prompt cache & `0.25 GiB` ViT LRU grow): `6.31` HW + `96.11/94.46` TensorFold CUDA (`84.50` resident LM weights + `1.65/0.00` Rank-0-only 32-layer ViT [pre-DP2] + `1.30` `1.5M` MLA KV pool + `5.20` activation arena + `3.46` runtime/graphs/MTP/staging) + `9.35/9.80` OS & NCCL shmem + `16.23/17.43` idle = `128.00 GiB` exact (OS & NCCL shmem then drops `9.35/9.80 → 7.55/8.52 GiB` under `rc2.4+` NCCL shmem trim). Peak stress deltas: Rank 0 `−7.92 GiB` (`3.32` prompt cache + `0.25` ViT LRU + `4.35` pinned/staging) → `8.31 GiB`; Rank 1 `−7.78 GiB` (`3.32 + 4.46`) → `9.65 GiB` |

</details>

---

### 2. Core Weight Comparison (Linear MTP Ablation): 2.56 bpw Direct-FP8 + E-Means vs Community EXL3 2.9 bpw Baseline

Baseline reference: the community [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) checkpoint running on TensorFold.

**Mixed-bit layout across the 37 Direct-FP8 MoE layers (`75.29 GiB`/Spark, 0-indexed `L0–L39`):**
- `28` layers: 2-bit gate/up (`W1/W3`) + 3-bit down-projection (`W_down` / `W2`) (`2.33 bpw`)
- `2` layers (`L15, L30`): 3-bit across all projections (`3.00 bpw`)
- `7` high-sensitivity layers (`L18–L19, L35–L39`): 3-bit gate/up + **4-bit down-projection (`W_down`)** (`3.33 bpw`)
- Remaining `3` MoE layers (`L20–L22`) + dense attention/head stay in `EXL3` (`~9.2 GiB`/Spark active resident GPU footprint loaded from `12.98 GiB`/Spark pre-built `rank-cache/`).
- **Pre-E-Means vs This Release:** `Prior Direct-FP8 (pre-E-Means)` uses the **identical `84.5 GiB` bit map** with a stock uniform 4-bit `W_down` codebook rounded via Hessian-weighted **LDLQ** ([QuIP#](https://arxiv.org/abs/2402.04396)-style error feedback). `This Release` upgrades **6 of the 7 4-bit `W_down` layers (`L18–L19, L35–L38`)** to Meta FAIR **E-Means** FP8 centroids (`+0.00 GiB`), while keeping `L39` on its uniform 4-bit LDLQ codebook (already `34.3 dB` Signal-to-Quantization-Noise Ratio [SQNR], where E-Means showed no additional gain).

All three columns below ran on the **same TensorFold engine with built-in linear MTP drafting (pre-MVT tree / pre-LiteTree)** (decode rows measured on short `<1K`-token prompts) to isolate the weight format and Direct-FP8 Tensor Core compute path cleanly:

| Metric | Baseline: Mia-AiLab EXL3 v3 2.9 bpw (`512K`) | Prior Direct-FP8 (`1M`, pre-E-Means) | **This Release: 2.56 bpw Direct-FP8 + E-Means (`1M`, Linear MTP)** |
|---|---:|---:|---:|
| Active resident weights / Spark | `95.9 GiB` (EXL3) | `84.5 GiB` (`75.3` FP8 + `9.2` EXL3) | **`84.5 GiB`** (`−11.4 GiB`/Spark, `−22.8 GiB` total) |
| Max context (per-req) / shared KV pool (total) | `512K` (`524,288`) / `2.0M` | `1M` (`1,048,576`) / `1.5M` | **`1M` (`1,048,576`) / `1.5M`** |
| Idle free UMA RAM (`Rank 0 / Rank 1`, matched pre-`NCCL_TRIM` engine) | `3.5 / 6.3 GiB` | `16.0 / 16.4 GiB` | **`16.0 / 16.4 GiB`** *(`+22.6 GiB` cluster headroom matching the `−22.8 GiB` weight reduction; rises to **`18.0 / 17.1 GiB`** on `v1214-spark-rc2.5`–`rc2.9` at the `1.57M` pool w/ `NCCL_TRIM` + 2-GPU Vision DP2 [or **`16.1 / 15.3 GiB`** at the updated `4.19M` default KV pool], `17.9 / 18.7` w/ 18 `rc2.5` flags OFF, `18.0 / 18.8` on `rc2.4`, `16.2 / 17.4` on `rc2.3`)* |
| Cold prefill — `46.5K` prompt (`tok/s`) | `2,119.9` (`21.96 s`, BF16 dequant) | `3,600.6` | **`3,603.5`** (**`1.70×`** / `+70.0%` vs EXL3; `rc2.1` pre-`NCCL_TRIM`) |
| Cold prefill — `128K` (`131K`-tok) synthetic NIAH (`tok/s`) | `— (skipped; 3.5 GiB UMA headroom)` | `3,842.3` | **`3,841.9`** (`1/1` needle pass, `~34.1 s` TTFT; `rc2.1` pre-`NCCL_TRIM` vs Table 1a's `142.9K`-tok natural corpus) |
| Short decode — `bs=1`, `192 tok` (`T=1`, code-heavy, think OFF) | `96.57 tok/s` | `100.10 tok/s` | **`101.77 tok/s`** (`+5.4%` vs EXL3, 1-run stochastic) |
| Short decode — `bs=1`, `256 tok` greedy (structured, think OFF) | `100.64 tok/s` | `88.54 tok/s` | `87.36 tok/s` (**`−13.2%` vs EXL3**) |
| Batch-4 decode — `bs=4` agg, `256 tok` greedy (think OFF) | `134.11 tok/s` (`33.5`/stream) | `143.04 tok/s` | **`142.20 tok/s`** (`+6.0%` vs EXL3; `35.6`/stream, `batch=1 == batch=4`) |
| Ground-truth NLL / PPL (50-prompt curated suite) | `— (40-prompt split not measured on EXL3)` | `1.41165` (`PPL 4.1027`) | **`1.39079`** (**`PPL 4.0180`**, `−2.06%` PPL vs pre-E-Means) |
| Ground-truth NLL / PPL (40-prompt 5-domain subset) | `— (not measured on EXL3)` | `0.78263` (`PPL 2.1872`) | **`0.75944`** (**`PPL 2.1371`**, `−2.29%` PPL vs pre-E-Means) |
| Ground-truth NLL (10-prompt high-entropy subset) | `4.11106` NLL | `3.92769` NLL | **`3.91617` NLL** *(`−0.195` NLL vs EXL3 on small `n=10` slice; full 40-prompt & WikiText-2 pending)* |
| Exact next-token KL vs EXL3 2.9 bpw (40-prompt 5-domain) | `0.000` (local ref) | `0.033645 nats/tok` | **`0.033615 nats/tok`** (`median 0.00177`; local EXL3 ref — see note) |
| Long-context first next-token vs EXL3 2.9 (15 prompts, `8K–64K`) | `15/15` (local ref) | `15/15` / `0.009597` mean KL | **`15/15` (`100%` top-1)** / **`0.009610` mean KL** |

**Honest speed, memory & quality notes:**
- **Speed vs EXL3:** Unpacking 2.56 bpw MoE codebooks directly onto Blackwell FP8 Tensor Cores delivers **`1.70×` faster cold prefill**, **`−22.8 GiB` lower cluster weight footprint**, and **`+6.0%` batch-4 decode** than `Mia-AiLab EXL3 2.9 bpw` (which dequantizes MoE weights to BF16). On single-stream (`bs=1`) `256`-token greedy decode, EXL3's `bs=1` quantized GEMV kernel is faster (`100.6` vs `87.4 tok/s`, `−13.2%`), while our release leads on `bs=4` aggregate and long-prefill workloads.
- **Quality, NLL & KL methodology:** Scored through the identical TensorFold tokenizer on our 50-prompt multi-domain evaluation suite (`40` multi-domain prompts up to `512` tokens across coding, prose, math, reasoning, and multilingual/QA, plus `10` high-entropy open-ended prompts; WikiText-2 PPL has not been run yet). Upgrading `L18–L19, L35–L38` 4-bit `W_down` grids to Meta FAIR **E-Means** centroids cuts 40-prompt ground-truth PPL by **`−2.29%`** (`2.187 → 2.137`). Because full FP8 weights exceed `256 GiB` UMA, exact FP64 next-token `KL(P_ref || P_cand)` is computed against a retained single-position `(50, 129280)` logit dump from local `EXL3 2.9 bpw` strictly as a community agreement check.

---

### 3. Live Decode Deep-Dive (`v1214-spark-rc2.1` + Opt-In `LiteTree-DSpark`, `512`-Tok `T = 0.7` Sweep)

<p align="center">
  <img src="assets/decode-deep-dive.png" alt="DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark — Live Decode Deep-Dive across code, prose, concurrency, and layer looping" width="100%" />
  <br />
  <sub><em>Measured on frozen weights using <code>v1214-spark-rc2.1</code> + opt-in <code>LiteTree-DSpark</code> (<code>512</code>-token <code>T = 0.7</code> sweep); <code>rc2.5</code>–<code>rc2.9</code> preserves and extends this stack (see Sections 0, 0a, and Historical Section 1a).</em></sub>
</p>

Measured live on the same frozen weights (`v1214-spark-rc2.1`, `<1K` prompt, `512`-token generations, realistic sampling `T = 0.7`, adaptive MTP tree draft with **Keyed Gumbel Hedge**, **INT8 Tensor-Core Markov Head**, and opt-in **`LiteTree-DSpark`** 458 KiB BF16 tree rescorer; `v1214-spark-rc2.5`–`rc2.9` builds directly on this stack with persisting L2, Programmatic Dependent Launch [PDL], `dense3_v4` banded decode projection kernels, 80-register Direct-FP8 MoE gate/up, grammar-aware MTP, and `rc2.9` streaming/repetition guards reported in Sections 0, 0a, and the collapsed Historical Release Certifications Section 1a above).

- *Why decode differs from Historical Sections 1a/1c & Section 2:* Longer `512`-token prose and `<think>` prompts at `T = 0.7` have lower draft acceptance than Section 1c's `T = 0` structured ledger/code micro-benchmarks, Section 1a's looped-depth `T = 0` runs, and Section 2's short thinking-OFF probes.
- *Opt-in `LiteTree-DSpark` vs Default MVT:* Across our 15-cell sweep (`10` representative rows below), enabling `LiteTree-DSpark` delivers **`+3.2%` geomean** speedup (range: `−1.0%` to `+12.4%`, peaking on reasoning code and `bs=4` `T = 1.0` prose).

| Workload / Mode (`<1K` prompt, `T = 0.7`, `512`-tok gen) | Concurrency | Aggregate (`tok/s`) | Per-Stream (`tok/s`) | Mean `tok/step` | Draft Accept | Mean TTFT |
|---|---:|---:|---:|---:|---:|---:|
| Code · Thinking OFF (`40L`) | `bs=1` | **`96.1`** | `96.1` | `4.00` | `74.9%` | `154 ms` |
| Code · Thinking OFF (`40L`) | `bs=4` | **`156.1`** | `39.0` | `3.25` | `84.7%` | `394 ms` |
| Code · Thinking ON (`40L`) | `bs=1` | **`74.6`** | `74.6` | `2.86` | `63.2%` | `210 ms` |
| Prose · Thinking ON (`40L`) | `bs=1` | **`62.4`** | `62.4` | `2.16` | `56.2%` | `203 ms` |
| Prose · Thinking OFF (`40L`) | `bs=1` | **`60.7`** | `60.7` | `2.08` | `54.5%` | `139 ms` |
| Prose · Thinking ON (`40L`) | `bs=2` | **`87.2`** | `43.6` | `1.97` | `64.4%` | `305 ms` |
| Prose · Thinking ON (`40L`) | `bs=4` | **`114.9`** | `28.7` | `1.72` | `67.9%` | `499 ms` |
| Prose · Thinking ON (`40L`, `T = 1.0`) | `bs=4` | **`118.7`** | `29.7` | `1.73` | `76.7%` | `506 ms` |
| Prose · Thinking ON · Opt-in `52L` Loop (`D=2`) | `bs=1` | **`47.7`** (`−24%` vs `40L`) | `47.7` | `2.02` | `61.4%` | `267 ms` |
| Prose · Thinking ON · Opt-in `64L` Loop (`D=3`) | `bs=1` | **`38.7`** (`−38%` vs `40L`) | `38.7` | `1.91` | `59.7%` | `330 ms` |

- **Speculative Decoding Stack (carried into `v1214-spark-rc2.5`–`rc2.9`):**
  - **Keyed Gumbel Hedge (on by default):** Zero-TV (distribution-exact) stochastic tree drafting synchronized with the CPU verifier's 53-bit SplitMix64 Gumbel stream.
  - **INT8 Tensor-Core Markov Head (on by default):** Per-row symmetric INT8 MTP draft scorer shrinking weights `31.56 MiB → 16.06 MiB` (inside GB10's `24 MiB` L2 cache) at `0.999986–0.999990` logit cosine similarity.
  - **`LiteTree-DSpark` (opt-in via `LITETREE_PATH` in `scripts/config.env`; `457.7 KiB` BF16 rescorer, `148.9 µs/round`, Apache-2.0 artifact in HF `adapters/`):** **`1.032×` geomean decode speedup** across the 15-cell sweep, with token-exact greedy `T = 0` parity and `12/12` bit-exact seeded determinism across `D = 1, 2, 3`.
- **KV Spill Restore (Isolated Warm Page-Cache Micro-Benchmarks, `8K–336K`):** Compressed Multi-Head Latent Attention (MLA) spill format (`890 B/tok` per Spark; `~285 MiB` of blocks at `336K`, or `298.9 MiB` including the `13.8 MiB` small-state file) with `34.8 GB/s` Grace ARMv9.2 `PMULL+CRC32X` integrity checks achieves warm Linux page-cache restore times of **`1.73 ms`** (`8K`), **`4.43 ms`** (`45K`), **`8.08 ms`** (`90K`), and **`26.42 ms`** (`336K`). For `v1214-spark-rc2.6` cold `O_DIRECT` chunk-slab + kernel AIO restores see Historical Section 1 above (expand *Historical Release Certifications*); for legacy POSIX cold-restart end-to-end TTFT (`18.3K` tok → `1,113 ms`, `4.84×` vs cold prefill), see Historical Section 1a above.

---

### 4. Capability & Reasoning Benchmarks

*Standalone end-to-end quantized serving sanity checks measured live on `2× DGX Spark` (because full FP8 weights exceed `256 GiB` UMA, these validate live serving accuracy and stability rather than deltas against an unmeasured local FP8 baseline).*

#### Frozen Direct-FP8 + E-Means Weights (`v1214-spark-rc2.1` + Opt-In `LiteTree-DSpark`)

| Benchmark | Split / Config | Verified Result | Engine / Notes |
|---|---|---:|---|
| **`AIME 2025 I & II (#11–#15)` (`40L`, `D = 1`)** | 10 hardest problems, `pass@1`, `bs=4`, `effort=high`, `T=0.7` | **`10/10` (`100.0%`)** | `10/10` natural `stop`, `73,216 tok` in `516.2 s` (**`141.83 agg tok/s`**, `35.5`/stream) |
| **`AIME 2025 I & II (#11–#15)` (`64L`, `D = 3`)** | 10 hardest problems, `pass@1`, `bs=4`, `effort=high`, `T=0.7` | **`10/10` (`100.0%`)** | Loop adapter enabled — `10/10 stop`, `75,006 tok` in `863.8 s` (**`86.84 agg tok/s`**, `21.7`/stream) |
| **`GPQA Diamond` (24/198 fixed slice, `40L`)** | Fixed deterministic 24-Q slice, `pass@1`, `bs=4`, `effort=high`, `T=0.7` | **`22/24` (`91.7%`)** | `24/24 stop`, **`610.1 s`** (`131.55 agg tok/s`, `32.9`/stream) vs `678.6 s` pre-LiteTree MVT (**`−10.1%` E2E wall-clock**) |
| **`GPQA Diamond` (24/198 fixed slice, `52L`)** | Fixed deterministic 24-Q slice, `pass@1`, `bs=4`, `effort=high`, `T=0.7` | **`22/24` (`91.7%`)** | Loop adapter enabled — `24/24 stop`, **`769.9 s`** (`100.30 agg tok/s`, `25.1`/stream) vs `801.2 s` pre-LiteTree MVT (`−3.9%` wall-clock; pre-LiteTree `23/24`, unseeded `T=0.7` variance) |
| **`AIME 2025 I` Effort Curve (15 problems)** | Separate `T=0.7` run: `low` / `high` / `max` (`pass@1`, `bs=4`) | **`15/15`** / **`14/15`** / **`15/15`** | `40L` — monotonic `<think>` scaling: `2,937 → 4,314 → 4,775` mean thinking tokens |

#### Earlier Direct-FP8 Revision Smoke Checks *(pre-E-Means uniform 4-bit `W_down`; same architecture before `−2.29%` PPL upgrade)*

| Benchmark | Split / Config | Verified Result | Notes |
|---|---|---:|---|
| [`IFEval`](https://arxiv.org/abs/2311.07911) smoke slice | `n=20`, `thinking=off` | **`19/20`** (`95.0%`) | Instruction following (IFEval verification protocol) |
| [`ChartQA`](https://arxiv.org/abs/2203.10244) smoke slice | `n=20`, lossless PNG vision | **`17/20`** (`85.0%`) | Augmented `10/10`, human `7/10` (ChartQA exact-match protocol) |
| [`BFCL v3`](https://gorilla.cs.berkeley.edu/leaderboard.html) | `n=200`, `thinking=on` | **`172/200`** (`86.0%`) | `200/200` clean `tool_calls` (simple `94%`, multiple `94%`, parallel `82%`, parallel-mult `74%`) |
| [`RULER`](https://github.com/NVIDIA/RULER) `64K + 128K` | `n=24`, `thinking=on` | **`24/24`** (`100.0%`) | `16/16` at 64K + `8/8` at 128K (`2.04M` prompt tokens up to `129K`/prompt) |

---

## Adaptive Looping (`D = 1 / 2 / 3` & `@auto`)

Opt-in recurrence executes middle layers `L24–L35` (`12` layers) `D` times (`40 / 52 / 64` total layer visits) using per-pass isolated Sliding Window Attention (SWA) rings and our native `1214` 3-pass recurrence adapter (`adapters/sushi-dsv41-loop-v1`, `~135.1 MiB` FP32, Apache-2.0, bundled in the live HF pack).

- **Adaptive `@auto` in `v1214-spark-rc2.3`:** With `TF_DS_LOOP_AUTO_ONLY=1`, `TF_DS_LOOP_THINK_ONLY=1`, and `TF_DS_LOOP_MIN_THINK_TOKENS=128`, requests using `"loop_mode": "auto"` stay at fast `40L` speed for routine turns (`<128` thinking tokens: **`109.7 tok/s`**, **`+29.2%`** vs `always-52L auto` `84.9 tok/s`, `bs=1`, `T=0`, `n=1` spot check), escalate to `52L` only inside deeper `<think>` spans at token index `128`, and downshift back to `40L` on `</think>` for fast visible post-`</think>` code output (**`103.32 tok/s`**, **`+28.7%`** vs `always-52L auto` `80.29 tok/s` visible; overall `82.30` vs `79.35 tok/s`). `TF_DS_LOOP_AUTO_ONLY=1` keeps explicit per-request `"loop_depth": 2` or `3` 100% invariant. Mixed-depth `bs=4` batches are live-verified bit-exact for non-escalating runs under `T=0`, `TF_DS_TREE_SPEC=1`, `TF_DS_DECODE_CACHE_COMMIT=1`, and for token-`128` escalation runs under `T=0, draft=false` (under `draft=true`, batch-dependent speculative window width shifts the round crossing token `128` by `1–4` tokens, which can cause benign output trajectory divergence at the transition while keeping pure `40L`/`52L` prefix caches 100% isolated with `0` cache poisoning).
- **Zero KV-pool regression & compatibility:** Adds `~0.15 GiB`/rank (`135.1 MiB` FP32 adapter + `21.2 MiB` per-pass SWA rings), fitting cleanly inside the `16.11 / 15.27 GiB` (Rank 0 / Rank 1) clean idle UMA headroom and Rank 0's `~0.97 GiB` boot-guard margin (`~0.82 GiB` remaining) at the default `4.19M` KV pool (`18.03 / 17.06 GiB` at `1.57M`; `17.91 / 18.71 GiB` at `1.57M` with 18 `rc2.5` flags OFF) without shrinking the KV pool. **Adapters trained on earlier DeepSeek-V4.1 checkpoint revisions (such as `1017`) are incompatible and rejected by `spark-setup`.**
- **Two-node placement:** Place `adapters/sushi-dsv41-loop-v1` at the **same host path on both Sparks (Rank 0 and Rank 1)** — `spark-setup start` and `scripts/start_1214.sh` bind-mount that directory read-only into both containers:

1. Launch with the native `1214` recurrence adapter enabled (same host path required on Rank 0 and Rank 1):
   ```sh
   ./scripts/spark-setup start --experimental-looping \
     --loop-adapter-dir /srv/models/dsv41-1214-hf-pack/adapters/sushi-dsv41-loop-v1
   ```

2. Opt in to `52` layers (`loop_depth=2`) or `64` layers (`loop_depth=3`) on hard turns (`bash`/`zsh`/`fish`):
   ```sh
   sh -c 'KEY="$(cat "${API_KEY_FILE:-$HOME/.local/state/dsv41-1214/api-key}")"; printf "header = \"Authorization: Bearer %s\"\n" "$KEY" | curl -sf -K - http://127.0.0.1:8888/v1/chat/completions -H "Content-Type: application/json" -d "$1"' sh '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"Prove every finite division ring is a field."}],"reasoning_effort":"high","loop_depth":2,"temperature":0.7,"max_tokens":4096}'
   ```

### Verified `2× DGX Spark` Multi-Depth Latency & Throughput (`v1214-spark-rc2.1` + `LiteTree-DSpark`)

| Depth & Mode | Layer Visits | Verify Forward Latency (`1 tok → 16-tok` verify batch) | `bs=4` Reasoning Eval (`tok/s` agg / per-stream) | `bs=1` Prose (`T=0.7`) | `AIME 2025 I & II` (`pass@1`) | `GPQA Diamond` 24-Q (`pass@1`) |
|---|---:|---:|---:|---:|---:|---:|
| **`D = 1`** (default) | `40` (`1.00×`) | `21.60 → 74.17 ms` | **`141.83`** (`35.5`/stream, AIME) / **`131.55`** (`32.9`/stream, GPQA) | **`62.4 tok/s`** | **`10/10` (`100%`)** | **`22/24` (`91.7%`)** |
| **`D = 2`** (opt-in) | `52` (`1.30×`) | `28.52 → 96.25 ms` | **`100.30`** (`25.1`/stream, GPQA, `−24%`) | **`47.7 tok/s`** (`−24%`) | — | **`22/24` (`91.7%`)** *(pre-LiteTree `23/24`)* |
| **`D = 3`** (opt-in) | `64` (`1.60×`) | `34.94 → 124.96 ms` | **`86.84`** (`21.7`/stream, AIME, `−39%`) | **`38.7 tok/s`** (`−38%`) | **`10/10` (`100%`)** | *(pre-LiteTree `22/24`)* |

*(Note: these small fixed slices validate multi-depth serving stability, latency, and throughput scaling rather than demonstrating a statistically significant accuracy gain over `D = 1`; keep `D = 1` as default and use `@auto` or explicit `D = 2 / 3` experimentally on hard prompts.)*

Full tuning parameters and tradeoff guidance live in [`docs/tuning-and-tradeoffs.md`](docs/tuning-and-tradeoffs.md).

---

## Sane Defaults & Parameter Tradeoffs (`v1214-spark-rc2.9`)

See [`docs/tuning-and-tradeoffs.md`](docs/tuning-and-tradeoffs.md) for the full engineering guide. At a glance:

| Setting | Default / Recommended | Notes |
|---|---|---|
| Container runtime | **Podman** (Docker optional) | Rootless Podman tested with `--ulimit memlock=-1` + CDI GPU spec; choose Docker in `wizard` (user in `docker` group on both Sparks). |
| Engine build tag | **`v1214-spark-rc2.9`** | Built from [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold/releases/tag/v1214-spark-rc2.9) (**12** audited external `sm_121` fatbins compiled & verified into `/opt/tensorfold/kernels`, **11** mapped to `TF_DS_*_FATBIN` defaults in `engine/Containerfile` because `TF_DS_DENSE3_FATBIN` selects `dsv41_dense3_v4.fatbin` [bundling v3+v4 decode] while `dsv41_dense3.fatbin` stays on disk for `TF_DS_DENSE_V4=0` fallback; `dsv41_tfq3.fatbin` carries 68 entries; plus `rc2.6` 3FS-inspired chunk-slab NVMe spill, `rc2.7` native full-vocab `LogitsProcessor` + OpenAI `logprobs` + default-OFF `WSPP0001`/`WSPT0001` weight-patch/trace ABI, `rc2.8` 80-register Direct-FP8 MoE gate/up + grammar-aware MTP speculation, and `rc2.9` DSML hold-cap, route-safe OpenAI SSE keepalives & repetition guard); defaults loaded from `engine/env.direct-fp8-1214.example` + `scripts/config.env` overrides. |
| `rc2.9` DSML Hold-Cap, SSE Keepalive & Repetition Guard | **`TF_SERVER_DSML_HOLD_MAX_BYTES=131072`, `TF_SERVER_SSE_DATA_KEEPALIVE_S=15`, `TF_DS_REP_GUARD=1`** | All 3 default to `0`/OFF in the compiled binary (Rank 0 server/host guards; `0` restores exact `rc2.8` behavior with zero CUDA/kernel edits). `HOLD_MAX_BYTES` (`128 KiB`, sized for large agentic file-edit arguments) fails open UTF-8-safely if an unclosed `<｜DSML｜` block stalls output; `SSE_DATA_KEEPALIVE_S` sends valid empty-delta JSON chunks on `/v1/chat/completions` every `15 s` (`/v1/completions` & `/v1/responses` keep `: ping\n\n`, `/v1/messages` keeps Anthropic `event: ping`, `0` leaked chat chunks); `TF_DS_REP_GUARD=1` (recipe-wired `TF_DS_REP_GUARD_MIN_TOKENS=192`, `TF_DS_REP_GUARD_MIN_REPS=8`; cycle period `p = 1` floor `max(64, min_reps)`, `p ∈ [2..64]` floor `max(min_tokens, min_reps × p)`) breaks degenerate unconstrained token loops in `< 5 s` (`finish_reason="length"`) while automatically bypassing all grammar-constrained (`json_object`, `json_schema`, `guided_regex`, `guided_choice`) and logit-controlled (`allowed_token_ids`, `logit_bias`, `soareverix`) requests (`0` FPs across `1.46M` archived tokens). |
| `rc2.8` Grammar-Aware MTP & 80-Reg MoE | **`TF_DS_TFQ3_FP8_GU_OPT=1`, `TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`** | All 3 default OFF in compiled binary (`=0` restores exact `rc2.7` behavior with `66/66` byte-identical baseline Direct-FP8 SASS). `GU_OPT=1` drops Direct-FP8 MoE gate/up registers `128 → 80` (`33.3% → 50.0%` occ, `0` spills; must match identically on both ranks because it is hashed into the TP2 startup digest). `GRAMMAR_SPEC=1` replaces `rc2.7`'s single-token fallback on constrained streams with true multi-token MTP speculation — combined `rc2.8` accelerates structured outputs **`2.16×–2.65×` (`bs=1`) / `1.43×–1.83×` (`bs=4`)** at `T=0, thinking=off` with `100%` bit-exact `draft=true == draft=false` parity (`PRUNE=1` prunes grammar-invalid draft-head candidates; `PRUNE=0` retains `99.3%` of the 6-cell weighted composite speedup as a clean kill-switch). |
| `rc2.7` Constrained Decoding & `logprobs` | **Per-request opt-in (`0` unconstrained overhead)** | Pass `response_format` (`json_object`/`json_schema`), `guided_regex`, `guided_choice`, `allowed_token_ids`, `logit_bias`, TensorFold's custom `soareverix` JSON object (weighted-choice / per-step logit priors; schema in [`zig/src/server/fields.zig`](https://github.com/Gdetrane/TensorFold/blob/v1214-spark-rc2.9/zig/src/server/fields.zig)), or `logprobs`/`top_logprobs` (`1..20`) on standard OpenAI routes (`p99 = 0.358 ms` `json_object` mask overhead at `bs=1, draft=false` on `rc2.8` [`0.371 ms` on `rc2.7`]; `49/50 @ 1K` & `50/50 @ 2K` adversarial JSON compliance; `0.0` exact FP64 `logprobs` error; `draft=true == draft=false` bit-exact parity; `logprobs=true` + `thinking=on` intentionally keeps `draft=false` to preserve exact forced-`</think>` budget-override `logprobs`). **Fail-closed note:** hitting `max_tokens` before a constrained JSON document closes fails closed (`HTTP 500` on non-streaming responses; in-stream SSE `error` payload + stream close when `stream=true`) rather than returning truncated JSON — size `max_tokens` accordingly (especially with thinking enabled) and handle SDK `500` retries. Engine-level optional binary weight-patch (`TF_DS_WSP_PATCH`) and Rank 0 trace (`TF_DS_WSP_DUMP`) hooks stay OFF unless explicitly set via `TF_*` overrides in `scripts/config.env` (note: custom host paths outside already-mounted model directories require manual container bind-mounts — there are no dedicated recipe mount fields; binary schema & encoders live in [`Gdetrane/TensorFold` `scripts/wsp/patch_format.py`](https://github.com/Gdetrane/TensorFold/blob/v1214-spark-rc2.9/scripts/wsp/patch_format.py)). |
| `rc2.6` Chunk-Slab NVMe Spill | **`TF_DS_SPILL_CHUNK_ENGINE=1`, `TF_DS_SPILL_CHUNK_AIO=1`, `TF_DS_SPILL_CHUNK_COMPACT=1`** | Lazily grown fixed-stride chunk slabs + ARM64 hardware CRC32X WAL + Podman-seccomp-safe raw Linux kernel AIO + idle group compaction (`14.4×` faster boot, `3.10×` faster commits, standalone `1.81×` Podman / `1.98×` bare-metal faster `336K` cold restores, `20 KiB` day-0 disk). `TF_DS_SPILL_GIB` caps **combined** `blocks.slab + small.slab` physical stride bytes (`+15.06%` block alignment stays *inside* the cap). Set `TF_DS_SPILL_CHUNK_ENGINE=0` for legacy POSIX store (strictly capped at `<= 128 GiB`: `NVME_SPILL_GIB > 128` with `TF_DS_SPILL_CHUNK_ENGINE=0` is rejected by both `spark-setup` and `start_1214.sh`). On `4 TB` Sparks, set `NVME_SPILL_GIB="512"` and `SPILL_MIN_FREE_GIB="100"` (or `--spill-gib 512 --spill-min-free-gib 100`, wiring `--spill-min-free-gib 100` + `TF_DS_SPILL_MIN_FREE_GIB=100` on both ranks; unset uses TensorFold's compiled `50 GiB` floor; full `512 GiB` occupancy draws `~1.09 GiB`/rank host RSS and requires `~910 GiB`/node upfront free NVMe). Setting `NVME_SPILL_GIB="0"` cleanly disables NVMe spill, omits all spill mounts/flags, and unsets all 16 residual spill/chunk/CRC/uring env vars. |
| Max context / shared KV pool | **`1M`** (`1,048,576`) / **`4.19M`** (`4,194,304`) (`CONTEXT_TOKENS` / `KV_POOL_TOKENS`, `--context` / `--kv-pool`) | Matches `1214` YaRN `1M` (`2^20`) window and allocates `3.48 GiB`/rank (`3,560 MiB` at `890 B/tok`, `4 × 2^20` tokens) of live GPU KV so `4` active streams (`STREAMS=4`) plus paused/queued agent sessions (up to `4–6` sessions at `600K` or `8` at `300K–500K` tokens) stay hot in GPU KV without `ContextFull`/eviction re-prefill thrashing, while keeping **`16.11 / 15.27 GiB`** (Rank 0 / Rank 1) clean idle UMA with 2-GPU Vision DP2 and **`8.41 / 8.44 GiB`** live loaded UMA under active `634K + 470K + 171K + 145K` traffic. Lowering to the historical `1.57M` (`1,572,864` = `1.5 × 2^20`) certification baseline reclaims `2,225 MiB` (`2.17 GiB`)/rank of MLA planes (`18.03 / 17.06 GiB` idle; `11.51 / 11.00 GiB` in the `rc2.5` 17-suite stress battery; `10.21 / 10.13 GiB` post-soak after the `rc2.9` 4-agent soak; `17.91 / 18.71 GiB` idle with 18 `rc2.5` flags OFF). |
| `rc2.5` Blackwell & algorithmic speedups | **All 18 certified flags ON in recipe** (default OFF in binary) | Radix/fused top-k & `u32` index scores, `4 MiB` persisting L2 + PDL, prefix/spill tries & fast slab placement, fast host BPE/SIMD JSON+SSE (`TF_DS_TOK_FAST`), fast vision prep (`TF_DS_VISION_FAST`), flat suffix + `O(1)` graph-cache LRU (`TF_DS_SUFFIX_FLAT`), `dense3_v4` (banded decode projection kernels), sparse MLA PTX `evict_first` (`.EF`) cache hints, 2-GPU Vision DP2 + async prep, async Engram prefill comm. Every flag can be independently set `=0` for bit-exact fallback. |
| UMA memory reclaim (`rc2.4+`) | **`ENGINE_NCCL_TRIM=1` + `ENGINE_MALLOC_TUNING=1`** | Trims NCCL shmem (`1,353 → 234–244 MiB`/Spark) and caps glibc arenas (`MALLOC_ARENA_MAX=2`), reclaiming `+3.25 GiB` cluster idle / `+4.39 GiB` cluster post-stress UMA. |
| Agentic & AIO hardening (`rc2.4+`) | **`TF_SERVER_KEEP_NONE_TOOLS=1`, `TF_SERVER_DSML_NESTED=1`, `TF_DS_PREIMAGE_MARK=1`, `TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000`** | Opt-in in compiled engine (bit-exact fallback when `0`); enabled by default in the serving recipe for KV-preserving `tool_choice="none"`, nested DSML parsing, pre-image swap caching, and 30s bounded Engram AIO recovery. |
| KV-slab headroom | **`TF_DS_SLAB_INIT_HEADROOM=16384`** | Caps upfront output reserve to `len + 16K` — cutting `bs=4` idle lockup `8×` (`12.50% → 1.56%` of the default `4.19M` KV pool; `33.33% → 4.17%` on the historical `1.57M` pool) — with seamless on-demand grow & `DtoD` relocation. |
| Prefix cache & NVMe spill | **`3 GiB`/rank RAM (`PROMPT_CACHE_GIB=3` / `--prompt-cache-gib`, `TF_DS_PROMPT_CACHE_GRID=512`, `TF_DS_DECODE_CACHE_COMMIT=1`)** + **`128 GiB` NVMe (`NVME_SPILL_GIB=128`, `4096` min tok)** | Both ranks allocate up to `3 GiB`/rank on demand; only Rank 0 runs TensorFold's boot-admission guard (`cuda.zig`), subtracting `10%` of `MemTotal` (`121.69 / 10 = 12.17 GiB`, printed as `12.2 GiB`) from Rank 0's `MemAvailable + per-CPU parked pages` right after model load (`~16.14 GiB`, `~0.03 GiB` before HTTP/Vision sidecar startup settles clean idle to `16.11 GiB`), leaving a `3.97 GiB` cap (`4 GiB` fails startup cleanly by `0.03 GiB`, `3 GiB` leaves `~0.97 GiB` margin; Rank 1 skips the Rank-0 guard and starts at `15.27 GiB` idle). Raising to `4 GiB` requires `KV_POOL_TOKENS <= 3145728` (reclaims `>= 0.87 GiB`/rank → Rank 0 cap `~4.84 GiB`, Rank 1 idle `~16.14 GiB`). When restarting into a **100%-full `512 GiB` spill store** (`1.09 GiB`/rank boot-recovery trie RSS), set `PROMPT_CACHE_GIB=2` (or `KV_POOL_TOKENS <= 3145728`) so Rank 0's boot guard keeps `~0.88 GiB` margin. Symmetric `TF_DS_SPILL_MIN_TOKENS=4096` + `--spill-min-tokens 4096` on both ranks; ARMv9.2 `PMULL+CRC32X` integrity checks. |
| Prefill interleave & Vision LRU | **`TF_DS_PREFILL_INTERLEAVE_CHUNK=1024` tok / `TF_DS_PREFILL_INTERLEAVE_MS=50` ms** & **`256 MiB` ViT LRU** | Yields prefill every `1024` tokens for a `50 ms` decode slice — proven `< 500 ms` Inter-Token Latency (ITL) at `bs=4` `40L` `12.2K` (fallback `512` tok / `100 ms` if heavy `D=2`/`D=3` or `>12.2K` prefills breach `500 ms`); `256 MiB` holds up to 24 max-patch 1080p frames. |
| Speculative drafting | **Gumbel Hedge + INT8 Markov** (default) | Opt in to `LiteTree-DSpark` by setting host `LITETREE_PATH` in `scripts/config.env` (same host path on both Sparks). |
| MoE routing | **Lossless (`router top_p = 1.0`)** | Zero routed-expert pruning; `batch=1 == batch=4` token-identical greedy parity. |
| GPU clock cap | **Recommended (manual `sudo`):** `2200 MHz` | `sudo nvidia-smi -lgc 0,2200` on both Sparks (resets on reboot); cuts GPU power `~35%` and thermals `~12 °C` vs unlocked boost at `−0.6%` decode / `−4.5%` prefill. |
| Engram (`189.1 GiB`) | **External (NVMe-backed)** | Official shards `47–48` fetched from upstream; streamed directly from NVMe. |

---

## Hardware & Software Prerequisites

Full machine-readable minimums and live-certified baseline versions live in [`manifests/certified-v1214-spark-rc2.9.json`](manifests/certified-v1214-spark-rc2.9.json) (checked automatically by `./scripts/spark-setup doctor`):

- **Compute & Interconnect:** 2× NVIDIA DGX Spark (GB10 `sm_121`, `128.00 GiB` unified LPDDR5X each [`121.69 GiB` Linux `MemTotal`]) connected via direct-attach 200 GbE ConnectX-7 RoCEv2 (`Ethernet MTU >= 4096` minimum recommended, **`4200` certified** for `4096`-byte RoCEv2 IB MTU; `GID 3` IPv4 index). Dual-rail 200 GbE (`rocep1s0f1,roceP2p1s0f1`, auto-detected by `doctor`/`wizard`) was used for all benchmarks above; single-rail 200 GbE works as a non-blocking fallback (not separately benchmarked).
- **Host Software (both Sparks):** Ubuntu `24.04` ARM64 / NVIDIA DGX OS `>= 7.2.0` (`Ubuntu 24.04.5 LTS`, `DGX OS 7.6.0`, kernel `7.0.0-1025-nvidia` certified; minimum kernel `>= 6.14.0`), NVIDIA driver **`>= 580`** (`580.178.04` certified) + CUDA **`>= 12.8`** minimum for Blackwell `sm_121` (**`13.0` certified**), Python **`>= 3.10`** (`3.12.3` certified), `git`, `rsync`, `huggingface_hub >= 0.34` (`hf` CLI), rootless `podman` (`4.9.3` certified + NVIDIA Container Toolkit `1.20.1` + CDI spec `<= 0.6.0` on Podman `4.9.x`, or Podman `>= 5.0`) OR optional `docker` (`29.6.2` certified, user in `docker` group on both Sparks). Internet access is required on **Head Spark only** (`git clone`, `fetch --sync-worker`, and `build-engine` all pull on Head and stream weights and the built container image to Worker Spark over SSH).
- **Headless Recommended (`multi-user.target`):** Stopping desktop GUI services (`sudo systemctl set-default multi-user.target && sudo systemctl isolate multi-user.target`, run over SSH or a local TTY) frees `~3–5 GiB` UMA RAM per Spark (checked by `./scripts/spark-setup doctor`; optional GB10 display-memory carveout reclaim frees an additional `~1.75 GiB` when explicitly opted in via `./scripts/spark-setup wizard --enable-carveout`, which sets `TF_CUDA_CARVEOUT=1` in `scripts/config.env` with no reboot required).
- **NVMe Storage (rank-split steady state per Spark — excl. OS/container/download cache):**
  - Per node (with `128 GiB` physical NVMe spill cap): **`407.12 GiB`/node (`~407.1 GiB`/node, `~814.2 GiB` cluster-wide)** (`90.0 GiB` rank weights/cache/overlay/kit/adapters [`75.29` `tfpw` + `12.98` `rank-cache` + `1.72` shared `dense-overlay`/`kit`/`adapters`/`tables`] + `189.12 GiB` external Engram shards `47–48` + `128.00 GiB` combined `blocks.slab + small.slab` physical NVMe spill cap — `+15.06%` `512 KiB` block-stride alignment stays *inside* the cap; day-0 allocation is only `20 KiB`), or **`279.12 GiB`/node (`~558.2 GiB` cluster-wide)** without NVMe spill (`NVME_SPILL_GIB="0"`).
  - Including the `~15.0 GiB` container image gives **`422.12 GiB`/node** exact (**plan `~425 GiB`/node** upfront minimum with repo/buffer), or **`472.12 GiB`/node** (**plan `~475 GiB`/node**) to fill all `128 GiB` spill above TensorFold's compiled `50 GiB` free-space floor, **`522.12 GiB`/node** (**plan `~525 GiB`/node**) with `SPILL_MIN_FREE_GIB="100"` (`./scripts/spark-setup wizard --spill-min-free-gib 100`), and **`906.12 GiB`/node** (**plan `~910 GiB`/node**) on `4 TB` Sparks to fill a `512 GiB` spill cap while keeping `100 GiB` free. If downloading the full `178.28 GiB` 2-rank HF pack to Head Spark before syncing Rank 1 to Worker Spark and pruning Rank-1-only files (`88.28 GiB`) from Head, add `88.28 GiB` temporary space on Head (**`495.4 GiB` peak excluding image / `510.4 GiB` exact — plan `~513 GiB` including image and repo/buffer**).

---

## Pre-Built Weight Pack Layout (`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`)

All operators serve directly from the pre-built, SHA-256-verified HuggingFace pack [`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`](https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8) (`338` files, `178.28 GiB`, zero offline rank-cache or quantization build required; see [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) for the complete file inventory and per-layer quantization details):

- **Rank-sharded Direct-FP8 MoE weights (`tfpw/`):** TensorFold Packed Weights (`TFPW`, `.fp8.tffpw`) across `37` MoE layers (`L00–L19, L23–L39`; `28` at `(2,3)`, `L15`/`L30` at `(3,3)`, `L18–L19, L35–L38` at `(3,4)` Meta FAIR E-Means `W_down`, `L39` at `(3,4)` LDLQ `W_down`, plus 5-bit fused shared expert at slot `384` alongside the `384` routed experts `0..383`), **`75.29 GiB` per rank** (`150.59 GiB` total). Place only `layer_*.rank0.fp8.tffpw` on Head Spark (Rank 0) and only `layer_*.rank1.fp8.tffpw` on Worker Spark (Rank 1).
- **Pre-built rank-sharded EXL3 dense/head/L20–L22 caches (`rank-cache/`):** `rank0of2-*.bin` on Head Spark and `rank1of2-*.bin` on Worker Spark, **`12.98 GiB` per rank** (`25.96 GiB` total; zero offline build).
- **Shared assets on both Sparks (`1.72 GiB` total):** `dense-overlay/` (`0.97 GiB`, incl. `model-vision.safetensors` for 2-GPU Vision DP2 and TensorFold-compatible `chat_template.jinja`), `kit/` (`0.62 GiB`, RoPE tables, token map, AOT helper cubins, vision gate biases), `tables/` (`~29 KiB`, `pw_fp8_tables.bin` `0a51fc71…` & `pw_v3_tables.bin` `18f891cf…`), optional `adapters/` (`0.13 GiB`, `LiteTree-DSpark` & `sushi-dsv41-loop-v1`), plus external official Engram shards `47–48` (`189.12 GiB`) fetched directly from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

---

## Repository Layout

```text
.
├── assets/                       # Verified spec & decode showcase cards + festive Santa whale
├── CREDITS.md                    # Upstream project & paper acknowledgments
├── docs/
│   ├── tuning-and-tradeoffs.md   # Memory budget, rc2.5–rc2.9 toggles, context/pool presets, thinking effort, D=1/2/3 tradeoffs
│   └── HF_MODEL_CARD.md          # HuggingFace model card & license/attribution specification
├── engine/                       # TensorFold Containerfile, build_engine.sh & v1214-spark-rc2.9 runtime env profiles
├── LICENSE                       # Apache License 2.0
├── manifests/
│   ├── latest.json               # Pointer to active certified release manifest
│   └── certified-v1214-spark-rc2.9.json  # Non-sensitive certified environment baseline, fatbins & parameter tradeoffs
├── model/
│   └── chat_template.jinja       # TensorFold-compatible DeepSeek-V4.1 Jinja chat template
├── NOTICE                        # Third-party license & attribution notices
├── scripts/
│   ├── spark-setup               # Turnkey CLI: doctor, plan, wizard, download-plan, fetch, build-engine, start/stop/status
│   ├── start_1214.sh             # Shell-agnostic 2-node launcher with rollback trap (Podman default, Docker optional)
│   ├── stop_1214.sh              # Clean 2-node teardown with error propagation
│   └── config.env.example        # Tracked cluster configuration template
├── skills/
│   └── deploy-2x-spark/SKILL.md  # Agent Install Skill (Claude Code / Codex / Agent Skills)
├── spark_setup/                  # Python package powering spark-setup (manifest, config, runtime, doctor, plan, wizard, cli, ssh)
└── tests/                        # Hygiene, manifest/plan, CLI/doctor/shell & runtime test suites
```

---

## Local Verification & Tests

Run the full unit test suite (standard mode, then `-O` mode to verify assert-free safety):

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest discover -s tests -v
```

---

## Acknowledgments

This project exists because of remarkable open-source engineering and research across the community:

1. **Antirez & [DwarfStar](https://github.com/antirez)** — Our first and deepest personal and technical thanks. Antirez's vertical, single-model optimization philosophy and the ideas explored around DwarfStar sparked the very first breakthroughs that started this entire `2× DGX Spark` journey.
2. **[TensorFold](https://github.com/ashhart/TensorFold) ([Ash Hart](https://github.com/ashhart)) & [Bertholomus AI](https://github.com/bertholomus/TensorFold)** (Spark-tuned fork: [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold)) — Massive thanks to **Ash Hart** for creating upstream TensorFold (the native Zig + CUDA inference engine, HTTP server, and EXL3 core) and to **Bertholomus AI** for the clean-room `deepseek-v41-zig` TP2 `dsv41` port (rank-cache architecture, RoCEv2 ring, vision tower, Engram reader, and DSML parser) that our Direct-FP8 fork builds on.
3. **[DeepSeek AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) & [3FS](https://github.com/deepseek-ai/3FS)** — For releasing `DeepSeek-V4.1-Flash-1214` under MIT and designing an architecture that makes a frontier, native `1M`-context open-weight model genuinely runnable on `2× DGX Spark`, as well as open-sourcing **3FS**, whose chunk-engine and direct-AIO primitives inspired our native Zig chunk-slab NVMe KV spill engine in `v1214-spark-rc2.6`.
4. **Sushi Engine** — Appreciation for the initial looped-transformer ideas that inspired our early recurrence experiments (and the `sushi-dsv41-loop-v1` adapter name), even though our native 3-depth multi-pass implementation evolved substantially.
5. **Shipped Papers & Evaluations**
   - **[QuIP#](https://arxiv.org/abs/2402.04396) / [QTIP](https://arxiv.org/abs/2406.11235)** — Hadamard incoherence rotation, LDLQ Hessian-weighted quantization, and trellis coding.
   - **E-Means (Meta FAIR)** — 4-bit centroid quantization powering our Direct-FP8 MoE down-projection (`W_down`) lookup table on `L18–L19, L35–L38`.
   - **DeepSeek MTP Markov Draft Heads (`1214`)** — Native 3-layer multi-token speculative drafting over `1214`'s built-in Markov draft heads.
   - **Marginal Value Theory (MVT) / Tree Speculation** — Cost-aware dynamic speculative tree budgeting and verification.
   - **[SoloSpec (NVLabs)](https://nvlabs.github.io/SoloSpec/)** — Temperature-aware speculative decoding insights inspiring our lossless Keyed Gumbel Hedge and `LiteTree-DSpark` BF16 tree rescorer.
   - **Evaluation Suites** — `AIME 2024/2025`, `GPQA Diamond`, `LiveCodeBench v6`, [`IFEval`](https://arxiv.org/abs/2311.07911), [`ChartQA`](https://arxiv.org/abs/2203.10244), [`RULER`](https://github.com/NVIDIA/RULER), [`BFCL v3`](https://gorilla.cs.berkeley.edu/leaderboard.html), and Google DeepMind `gbench` (benchmark methodology).
6. **Additional Upstream Foundations**
   - **[ExLlamaV3](https://github.com/turboderp-org/exllamav3) (`turboderp`)** — We still rely directly on `EXL3` quantization on the `~9.2 GiB/rank` active dense attention projections, Lightning Indexer, Engram projections (`layers.{1,14}.engram.wkv`), `lm_head`, and `L20–L22`.
   - **[Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)** — Acknowledged for our initial `2× DGX Spark` starting recipe and for the MIT-licensed `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` dense/head base (where retained in the overlay).

---

<details>
<summary>🎄 Holiday 2026 Easter Egg — Santa Whale</summary>
<p align="center">
  <img src="assets/santa-whale.gif" alt="Festive Santa-themed DeepSeek-inspired whale" width="640" />
  <br />
  <sub><em>Editable SVG source: <a href="assets/santa-whale.svg">assets/santa-whale.svg</a></em></sub>
</p>
</details>

---

## License

Code, scripts, and documentation are licensed under the **Apache License 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [CREDITS.md](CREDITS.md). Model weights and adapters are distributed separately under their respective licenses (`MIT` for `deepseek-ai/DeepSeek-V4.1-Flash-1214` and retained `Mia-AiLab` EXL3 v3 dense/head base; `Apache-2.0` for original Direct-FP8 shards, `LiteTree-DSpark`, and `sushi-dsv41-loop-v1`).
