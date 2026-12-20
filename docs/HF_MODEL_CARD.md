---
license: other
license_name: mit-and-apache-2.0
license_link: https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8/blob/main/NOTICE
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
pipeline_tag: text-generation
library_name: tensorfold
tags:
  - deepseek
  - deepseek-v4.1-flash
  - moe
  - quantized
  - direct-fp8
  - e-means
  - exl3
  - dgx-spark
  - gb10
  - sm_121
  - 1m-context
  - tensorfold
---

# DeepSeek-V4.1-Flash-1214 — `2× DGX Spark` Direct-FP8 Pack (`2.56 bpw` MoE + `EXL3` Dense)

<p align="center">
  <img src="assets/hero-spec-card.png" alt="DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark — 2.56 bpw Direct-FP8 specifications and benchmarks" width="100%" />
  <br />
  <sub><em>Note: The overview card above reflects the <code>rc2.1</code>–<code>rc2.3</code> baseline (<code>16.3 GiB</code> idle UMA); pairing these unchanged weights with TensorFold <strong><code>v1214-spark-rc2.4</code></strong> raises clean idle UMA headroom to <strong><code>18.0 / 18.8 GiB</code></strong> (<code>17.95 / 18.77 GiB</code>) per Spark and post-stress UMA by <code>+2.52 / +1.87 GiB</code> via NCCL shmem trimming and glibc arena tuning.</em></sub>
</p>

> **Important naming disclosure (`-FP8`):** This repository is named `-FP8` because Blackwell (`sm_121`) Tensor Cores execute **Direct-FP8 (`E4M3`) compute** directly from custom quantized codebooks — **it is not dense 8-bit FP8 weight storage** (dense 8-bit FP8 requires `~514 GiB` for the 552B MoE/dense parameters alone, or `~703 GiB` including the `189.1 GiB` Engram tables, exceeding `256 GiB` cluster UMA). Active resident GPU weights (`~84.5 GiB`/Spark, `~2.63 bpw` effective overall) combine **37 MoE layers in custom `2.56 bpw TFQ3` (TensorFold 3-bit-class codebook) Direct-FP8 quantization** (`75.29 GiB`/rank, upgraded with Meta FAIR E-Means 4-bit centroids on 6 critical `W_down` layers `L18–L19, L35–L38` + uniform 4-bit LDLQ on `L39`) with **`EXL3` dense/attention/head + `L20–L22` layers** (`~9.2 GiB`/rank active resident GPU memory loaded from `12.98 GiB`/rank pre-built binary rank caches). The **`189.1 GiB`/node** official Engram N-gram lookup tables remain external and are streamed directly from local NVMe from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

Pre-quantized, **zero offline rank-cache build** weight pack (`338` files, **`178.28 GiB`** total across both TP2 ranks) for serving [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (**552B MoE**, asymmetric Causal Encoder-Decoder: `8B` active prefill / `16B` active decode; `40` base layers `L00–L39`, where loop depths `D = 1 / 2 / 3` correspond to `40L / 52L / 64L` layer visits) at **native `1M` context (`1,048,576` tokens)** with **lossless MoE routing (`router top_p = 1.0`)** and **Vision enabled** on **two NVIDIA DGX Spark (GB10, `sm_121`, `128.00 GiB` UMA each)** over Dual-Rail 200 GbE RoCEv2.

- **Companion serving recipe & setup CLI (`doctor` / `wizard`):** [`mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks) (Apache-2.0)
- **Inference engine fork:** [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold) tag **`v1214-spark-rc2.4`** (Apache-2.0)

---

## Package Contents (`338` Files, `178.28 GiB` Total — Zero Offline Rank-Cache Build Required)

Because `rank-cache/` ships pre-built, stripped TP2 TensorFold caches alongside `dense-overlay/`, operators can download, verify, build the container image from source, and serve directly with **zero offline `tf-dsv41-rank-cache` build step**.

| Path | Files | Contents | On-Disk Size |
|---|---:|---|---:|
| `tfpw/` | `74` | 37 Direct-FP8 MoE layers (`L00–L19`, `L23–L39` × `rank0`/`rank1`, `.fp8.tffpw`): 384 routed experts + 5-bit fused shared expert (`@384`), `L15` & `L30` at `(3,3)` `K=3`, `L18–L19` & `L35–L38` 4-bit Meta FAIR **E-Means** `W_down`, `L39` 4-bit LDLQ `W_down` | `75.29 GiB`/rank (`150.59 GiB` total) |
| `rank-cache/` | `2` | Pre-built, stripped TP2 TensorFold `EXL3` rank caches (`rank0of2-9734ed35dce522b5b09a.bin` & `rank1of2-d9f67b62d040d8b8d94b.bin`), retaining all `15,543` active dense/attention/indexer/`engram.wkv`/`lm_head`/`L20–L22`/MTP tensors (`~9.2 GiB`/rank active resident GPU footprint — the `3.78 GiB` on-disk delta holds container headers, tensor index tables, alignment padding, and auxiliary/MTP metadata; stripped of `173.4 GiB` of unused EXL3 MoE experts) | `12.98 GiB`/rank (`25.96 GiB` total) |
| `dense-overlay/` | `21` | Vision encoder (`model-vision.safetensors`, `925.6 MiB`, `266` tensors), `config.json`, `quantization_config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors.index.json`, TensorFold-compatible `chat_template.jinja`, `LICENSE`, `encoding/` (mount read-only as `/model:ro` on both Sparks) | `0.97 GiB` (`~994 MiB`) |
| `kit/` | `225` | `dsv41_token_map.json`, `1M`-context RoPE tables (`rope*.f32`), AOT & CUDA `sm_121` cubins, `vision/gate_bias_vl.safetensors` (`43/43` tensors), and `LICENSES/` | `0.62 GiB` (`~636 MiB`) |
| `adapters/` *(optional)* | `9` | Native `1214` 3-depth recurrence adapter (`adapters/sushi-dsv41-loop-v1/`, `~135.1 MiB` FP32) + `LiteTree-DSpark` BF16 tree rescorer (`adapters/litetree_dspark_v1.bin`, `457.7 KiB` + metadata JSON) | `0.13 GiB` (`~136 MiB`) |
| `tables/` | `2` | `pw_fp8_tables.bin` (`13,328 B`, E-Means 4-bit Direct-E4M3 LUT, `sha256` prefix `0a51fc71…`) + `pw_v3_tables.bin` (`16,384 B`, `K=5` shared-expert LUT, `18f891cf…`) | `< 0.01 GiB` (`~29 KiB`) |
| `assets/` | `1` | `assets/hero-spec-card.png` (architecture & verified benchmark overview card) | `< 0.01 GiB` (`~5.3 MiB`) |
| Root metadata | `4` | `README.md`, `NOTICE`, `manifest.json` (`336` payload entries), `SHA256SUMS.txt` (`336` checksum lines) | `< 0.01 GiB` (`~150 KiB`) |
| **Total bundled** | **`338`** | *(Plus `.gitattributes` in git tree)* | **`178.28 GiB`** |

### External Dependency — `189.1 GiB`/Node Official Engram Shards (Not Bundled)

To avoid re-hosting unmodified upstream N-gram tables, fetch the two official Engram shards directly from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) onto both Sparks:

- `model-00047-of-00048.safetensors` (`94.56 GiB`)
- `model-00048-of-00048.safetensors` (`94.56 GiB`)

### Split NVMe Disk Provisioning & Exact `128.00 GiB` UMA Closure

- **Per-node steady-state NVMe disk (rank-split, excl. OS, container image, and download cache):**
  - `75.29 GiB` (`tfpw` 1 rank) + `12.98 GiB` (`rank-cache` 1 rank) + `1.72 GiB` (shared `dense-overlay` + `kit` + `adapters` + `tables`) + `189.13 GiB` (external Engram shards `47–48`) + `128.00 GiB` (NVMe Spill v2 cap) = **`~407.1 GiB`/node** (`~279.1 GiB`/node without NVMe spill) → **`~814.2 GiB` cluster-wide** (plan **`~425 GiB`/node** free NVMe to include the `~12–15 GiB` container image, plus `~88 GiB` temporary space on Rank 0 if downloading both ranks locally before syncing Rank 1 to the worker Spark).
- **Exact `128.00 GiB` per-node UMA closure (`v1214-spark-rc2.4`, `1M` ctx, `1.5M` KV pool, `ENGINE_NCCL_TRIM=1` + `ENGINE_MALLOC_TUNING=1`):**
  - `6.31 GiB` hardware-reserved (`121.69 GiB` Linux-visible `MemTotal`)
  - `+ 96.11 GiB` TensorFold CUDA startup (`84.50 GiB` active resident weights [`75.29` Direct-FP8 MoE + `~9.2` active EXL3 dense/head/`L20–L22` loaded from `12.98 GiB` on-disk `rank-cache`] + `1.30 GiB` `1,572,864`-token MLA KV pool [`890 B/tok`] + `5.20 GiB` activation arena + `5.11 GiB` CUDA runtime/graphs/MTP/staging)
  - `+ 7.63 GiB` (Rank 0) / `6.81 GiB` (Rank 1) Linux OS/host + trimmed NCCL shmem (`234.0 MiB`/Spark, down from `1,353.4 MiB`) + Rank 0 HTTP/ViT overhead
  - `+ 17.95 GiB` (Rank 0) / `18.77 GiB` (Rank 1) **clean idle `MemAvailable`** (pre-allocation, before the on-demand `4 GiB` prompt cache and `0.25 GiB` Rank 0 Vision LRU grow) = **`128.00 GiB` exact** (`0.00 GiB` residual; **`+3.25 GiB` cluster-wide** vs same-binary toggles-OFF `16.32 / 17.15 GiB`).
  - After full multi-workload validation stress (incl. `4× 36.2K` concurrent long-context streams, contended prefill interleave, and `128K` cold prefill), `MemAvailable` remains **`14.39 GiB` (Rank 0) / `15.09 GiB` (Rank 1)** — **`+2.52 / +1.87 GiB`** (`+4.39 GiB` cluster-wide) above `rc2.3` (`11.87 / 13.22 GiB`), with glibc 64 MiB arenas capped (`1,603.4 → 164.6 MiB` Rank 0) and Rank 1 `[heap]` capped (`2,256.9 → 420.3 MiB`).

---

## Verified Live Measurements (`2× DGX Spark GB10`, Dual-Rail 200 GbE RoCEv2, `2200 MHz` GPU Cap)

All direct hardware numbers below are measured live on `2× DGX Spark GB10` over Dual-Rail 200 GbE RoCEv2 (`context = 1,048,576`, KV pool `1,572,864`, `4 GiB` RAM prefix cache, `128 GiB` NVMe Spill v2, lossless MoE `router top_p = 1.0`, `TF_DS_VISION = 1`). `v1214-spark-rc2.4` UMA reclaim & agentic hardening measurements are listed separately from `v1214-spark-rc2.3` direct `read1(4096)` micro-benchmarks, `v1214-spark-rc2.1` `T = 0.7` sweeps, and historical pre-E-Means smoke checks.

### 1. `v1214-spark-rc2.4` Memory Reclaim & Agentic/I/O Hardening (Unchanged Frozen Weights)

| Capability / Measurement (`v1214-spark-rc2.4`) | `rc2.3` / OFF Baseline | **`v1214-spark-rc2.4` Verified** | Scope / Notes |
|---|---:|---:|---|
| Clean idle `MemAvailable` (Rank 0 / Rank 1) | `16.32 / 17.15 GiB` *(same-bin OFF)* | **`17.95 / 18.77 GiB`** | **`+1.63 / +1.62 GiB`** (`+3.25 GiB` cluster); `/dev/zero` NCCL shmem `1,353.4 → 234.0 MiB`/Spark |
| Post-stress `MemAvailable` (multi-workload suite incl. `4× 36.2K` + `128K` prefill) | `11.87 / 13.22 GiB` *(`rc2.3`)* | **`14.39 / 15.09 GiB`** | **`+2.52 / +1.87 GiB`** (`+4.39 GiB` cluster); `100%` `T = 0` SHA-256 parity & `8/8` `bs=1 == bs=4` invariance |
| Peak `128K` cold-prefill `MemAvailable` (`cached_tokens=0`) | `16.18 / 16.86 GiB` | **`17.80 / 18.46 GiB`** | **`+1.62 / +1.61 GiB`** headroom; same-binary cold prefill delta `−0.07%` (`8K`) to `−0.64%` (`32K`), `−0.36%` (`128K`) |
| Contended `bs=4` prefill interleave ITL (`16K` / `32K` cold joiner, `< 500 ms`) | `399.1 / 391.6 ms` | **`390.2 / 385.4 ms`** | Median max ITL (`1024 / 50 ms`); `4/4` exact needle recall on `4× 36.2K` (`~145K` active KV) |
| `tool_choice="none"` KV prefix reuse (`TF_SERVER_KEEP_NONE_TOOLS=1`) | `0` cached / `5` tok | **`1,536` cached (sync & SSE)** / **`291` tok (`== auto`)** | `0` tool calls emitted; fixes OpenAI & Anthropic `/v1/messages/count_tokens` prefix-cache bust |
| Nested DSML tool-call parser (`TF_SERVER_DSML_NESTED=1`) | `91/144` (truncated) | **`144/144` spaced & `150/150` unspaced exact** | Balanced depth tracking (`<｜DSML｜tool_calls>` & `<｜DSML｜function_calls>`), 100% sync == SSE parity |
| Pre-image text snapshot on image swap (`TF_DS_PREIMAGE_MARK=1`, `2,461`-tok prompt) | `0` cached | **`1,024` cached tokens** | `red → blue` image swap reuses pre-image text prefix with `0` cross-image KV leakage |
| Engram Linux AIO deadline (`TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000`) | Unbounded wait | **30s monotonic deadline + `-EAGAIN` reap-retry** | Use-after-free-safe slot abandonment on NVMe stall; `6/6` fault tests pass; `0%` steady-state overhead |

### 1b. Carried-Forward `v1214-spark-rc2.3` Direct `read1(4096)` Micro-Benchmarks (`T = 0` Greedy)

Measured with `TF_DS_TREE_SPEC=1` + `TF_DS_TREE_TEMP_ONLY=1` (greedy linear MTP drafting; opt-in `LiteTree-DSpark` is inactive at `T = 0`, explaining higher decode throughput than Table 2's stochastic `T = 0.7` `512`-token prose/code sweeps):

| Capability / Measurement (`v1214-spark-rc2.3`, `T = 0` greedy) | Verified Live Result | Scope / Notes |
|---|---:|---|
| Steady-state decode (`bs=1`, `8.5K` structured ledger prompt, `1,400`-tok gen, `reasoning_effort="low"`, `n=3` med) | **`115.4 tok/s`** (`40L` `D=1`) / **`88.0 tok/s`** (`52L` `D=2`) | Direct `read1(4096)` SSE streaming (`115.38` / `87.98 tok/s`) |
| `4× 290.6K`-token concurrent streams (`max_tokens=131,072` each, `reasoning_effort="none"`) | **`99.90%` cache reuse (`290,304` tok), `0` drops** | `4/4` HTTP `200`, `0.81–2.46 s` Turn-2 warm-cache TTFT; `TF_DS_SLAB_INIT_HEADROOM=16384` cuts `bs=4` idle output-headroom lockup **8×** (`33.33% → 4.17%`) with bit-exact mid-decode grow (`16K → 16.9K`) and overlapping `DtoD` shift |
| Adaptive `@auto` depth (`TF_DS_LOOP_AUTO_ONLY=1`, `TF_DS_LOOP_THINK_ONLY=1`, `TF_DS_LOOP_MIN_THINK_TOKENS=128`, `bs=1`, `n=1` spot checks) | **`109.7 tok/s`** routine (**`+29.2%`**) / **`103.3 tok/s`** visible code (**`+28.7%`**) | Routine Python (`91`-tok prompt, `55` think + `457` code, `effort="low"`) stays `40L` (`109.72 tok/s`) vs `always-52L auto` (`84.89 tok/s` with `TF_DS_LOOP_THINK_ONLY=0`, `TF_DS_LOOP_MIN_THINK_TOKENS=0`). Deep coding (`214`-tok prompt, `1,088` think + `512` visible code, `effort="high"`) escalates to `52L` at think token `128` (`74.71 tok/s` in `<think>`) and downshifts to `40L` on `</think>` (`103.32 tok/s` visible vs `always-52L auto` `80.29` visible / `79.35` overall and explicit `52L` `80.20` visible / `79.38` overall; overall `@auto` is `82.30 tok/s`, `+3.7%`, with one `~76 ms` `</think>` burst overlap). `TF_DS_LOOP_AUTO_ONLY=1` keeps explicit `D=2`/`D=3` untouched |
| Mixed-depth `bs=4` parity — Run A (non-escalating) & Run B (token-`128` escalation) | **Run A: `4/4` bit-exact (`TF_DS_TREE_SPEC=1 + DC=1`); Run B: `4/4` bit-exact (`draft=false`)** | Run A: concurrent `40L + 52L + @auto` (routine) `+ @auto` (`effort="none"`). Run B: concurrent `40L + 52L + @auto` (`effort="high"` escalation) `+ @auto` (`effort="none"`) (under `draft=true`, batch-dependent speculative window width shifts the round crossing token `128` by `1–4` tok, which can cause benign trajectory divergence while keeping pure `40L`/`52L` prefix caches 100% isolated); follow-up `52L` probe after hybrid `5,610`-tok prompt + `768`-tok think `@auto` reuses `5,120` prompt-only tokens (`0` decode-checkpoint leakage) |
| Contended `bs=4` prefill interleave (`1024 / 50 ms`, `3× 240`-tok `40L` decodes + `12,227`-tok prefill, `n=2`, `666` intervals) | **Worst overlap `p95` `386.7 ms` · Abs max `422.5 ms` (`0/666 >= 500 ms`)** | Prefill mean `2,583.1 tok/s`; worst-stream full `p95 = 363.2 ms`, worst-stream overlap `p95 = 386.7 ms` (`77.5 ms` headroom). Fallback: drop to `512 / 100 ms` if heavy `bs=4` `D=2`/`D=3` or `>12.2K` prefills breach `500 ms` |
| Multi-turn Vision + KV Prefix Warm Replay (`17× 1080p` frames, `TF_DS_VISION_PREP_CACHE=1`, `256 MiB` LRU, `n=3` med) | **`22.5 s` → `3.20 s` → `1.49 s`** *(end-to-end turn wall-clock med)* | Combines KV prefix reuse (`15,360` / `16,384` cached tokens) + Rank 0 ViT patch-prep LRU (no isolated `TF_DS_VISION_PREP_CACHE=0` control in this row): Turn 1 cold (`15.5K` tok) → Turn 2 (`15.4K` hit) → Turn 3 (`16.4K` hit) |

### 2. Core Prefill, Decode & Reasoning Baselines (Same Frozen Weights)

| Metric | Verified Result | Engine / Scope Notes |
|---|---:|---|
| Cold prefill (`46.5K` / `128K` needle-in-a-haystack) | **`3,603.5`** / **`3,841.9 tok/s`** | `1.70×` faster than `EXL3 2.9 bpw` (`2,119.9 tok/s` at `46.5K`); `1/1` needle pass at `128K` |
| `512`-tok `T = 0.7` decode (`<1K` prompt, `v1214-spark-rc2.1` + opt-in `LiteTree-DSpark`) | **`96.1`** (`bs=1`) / **`156.1`** (`bs=4` agg, `39.0`/stream) **`tok/s`** | Code, thinking OFF (`62.4` `bs=1` / `114.9` `bs=4` agg [`28.7`/stream] on thinking-ON prose; `47.7` at `52L` `D=2`, `38.7` at `64L` `D=3`) |
| `AIME 2025 I & II (#11–#15)` (`bs=4`, `effort="high"`, `T=0.7`) | **`10/10` (`100%`)** at `D=1` (`40L`) & `D=3` (`64L`) | `141.83 agg tok/s` (`35.5`/stream, `D=1`, `516.2 s`) / `86.84 agg tok/s` (`21.7`/stream, `D=3`, `863.8 s`), `100%` natural `stop` (`v1214-spark-rc2.1` + `LiteTree`) |
| `GPQA Diamond` (24-Q slice, `bs=4`, `effort="high"`, `T=0.7`) | **`22/24` (`91.7%`)** at `D=1` (`40L`) & `D=2` (`52L`) | `610.1 s` (`D=1`, `131.55 agg tok/s`, `32.9`/stream) / `769.9 s` (`D=2`, `100.30 agg tok/s`, `25.1`/stream), `24/24` natural `stop` |
| `AIME 2025 I` effort scaling (`low` / `high` / `max`, `40L`) | **`15/15`** / **`14/15`** / **`15/15`** | Monotonic `<think>` scaling: `2,937 → 4,314 → 4,775` mean thinking tokens |
| Ground-truth NLL / PPL (50-prompt / 40-prompt multi-domain suite) | **`1.39079` (`PPL 4.0180`)** / **`0.75944` (`PPL 2.1371`)** | `−2.06%` / `−2.29%` PPL vs pre-E-Means uniform 4-bit `W_down` (`0.033615` mean KL vs local `EXL3 2.9 bpw`; `15/15` top-1 at `8K–64K`) |

### 3. Historical Pre-E-Means Smoke Checks (Prior Uniform 4-Bit `W_down` Weights)

Measured on the earlier pre-E-Means uniform 4-bit `W_down` revision (identical 37-layer bit allocation before the `−2.29%` PPL Meta FAIR E-Means upgrade):

| Suite | Split / Config | Verified Result |
|---|---|---:|
| `IFEval` smoke slice | `n=20`, `thinking=off` | **`19/20`** (`95.0%`) |
| `ChartQA` smoke slice | `n=20`, lossless PNG vision | **`17/20`** (`85.0%`) |
| `BFCL v3` tool calling | `n=200`, `thinking=on` | **`172/200`** (`86.0%`, `200/200` valid tool calls) |
| `RULER` `64K + 128K` long-context | `n=24`, `thinking=on` | **`24/24`** (`100.0%`) |

---

## Verified `v1214-spark-rc2.4` Runtime Toggle Block

All `v1214-spark-rc2.4` engine features are opt-in in compiled engine defaults (bit-exact `rc2.3` fallback when unset/`0`) and pre-configured by the companion recipe (`engine/env.direct-fp8-1214.example`, `scripts/config.env.example`, and `./scripts/spark-setup`):

```bash
# Verified v1214-spark-rc2.4 container env flags (2x DGX Spark, 128.00 GiB UMA/node)
# Compiled-in engine defaults remain backward-compatible opt-in (0 = legacy behavior).
-e NCCL_MAX_NCHANNELS=4                # ENGINE_NCCL_TRIM=1: trims /dev/zero NCCL shmem 1,353 -> 234 MiB/Spark (+3.25 GiB cluster idle)
-e NCCL_BUFFSIZE=2097152
-e NCCL_PROTO=Simple
-e MALLOC_ARENA_MAX=2                  # ENGINE_MALLOC_TUNING=1: caps glibc arenas/heap under sustained load (+4.39 GiB cluster post-stress)
-e MALLOC_MMAP_THRESHOLD_=131072
-e MALLOC_TRIM_THRESHOLD_=131072
-e TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000   # 30s monotonic Engram Linux AIO deadline + -EAGAIN reap-retry (0=legacy)
-e TF_SERVER_KEEP_NONE_TOOLS=1         # keeps prompt tool schema on tool_choice="none" (KV cache hit, 0 tool calls emitted)
-e TF_SERVER_DSML_NESTED=1             # balanced nested DSML + <｜DSML｜function_calls> parser (sync & SSE exact)
-e TF_DS_PREIMAGE_MARK=1               # grid-aligned pre-image text snapshot mark for zero-leakage image-swap KV reuse
-e TF_DS_POOL=1572864                  # 1.5x native 1M context MLA KV pool (1,572,864 tokens; 1,335 MiB/rank)
-e TF_DS_PROMPT_CACHE_GIB=4            # 17.95 / 18.77 GiB clean idle UMA pre-alloc (14.39 / 15.09 GiB post-stress)
-e TF_DS_DECODE_CACHE_COMMIT=1         # checkpoint accepted decode prefixes at 512-tok grid crossings (auto-skipped on hybrid @auto)
-e TF_DS_PROMPT_CACHE_GRID=512         # 512-tok cache & NVMe spill grid (compiled-in default: 2048)
-e TF_DS_VISION_PREP_CACHE=1           # Rank 0 SHA-256 LRU for prepared ViT image patches
-e TF_DS_VISION_PREP_CACHE_MIB=256     # holds up to 24 max-patch 1080p frames (raise to 512 for 25-49 frames)
-e TF_DS_PREFILL_INTERLEAVE_CHUNK=1024 # proven <500 ms ITL (390/385 ms med max @ 16K/32K); drop to 512/100 if D=2/D=3 breaches 500 ms
-e TF_DS_PREFILL_INTERLEAVE_MS=50
-e TF_DS_SLAB_INIT_HEADROOM=16384      # caps initial KV reserve to len+16K (4.17% lockup at bs=4) + on-demand grow/relocate (0=legacy)
-e TF_DS_LOOP_AUTO_ONLY=1              # scopes THINK_ONLY & MIN_THINK_TOKENS strictly to loop_mode="auto" (explicit D=2/D=3 invariant)
-e TF_DS_LOOP_THINK_ONLY=1             # downshifts @auto to fast 40L on visible output after </think>
-e TF_DS_LOOP_MIN_THINK_TOKENS=128     # keeps @auto at 40L for tokens 0..127 of <think>; escalates to 52L at token index 128
-e TF_DS_SPILL_MIN_TOKENS=4096         # symmetric on BOTH Rank 0 and Rank 1 (+ CLI --spill-min-tokens 4096; env takes precedence on leader gate)
```

---

## Quick Verification & Usage

1. **Download & verify integrity (top-level `SHA256SUMS.txt` verifies all `336/336` payload files):**
   ```bash
   hf download mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 --local-dir /srv/models/dsv41-1214-hf-pack
   cd /srv/models/dsv41-1214-hf-pack && sha256sum -c SHA256SUMS.txt
   ```
   *(Each node only needs its own rank shards: Rank 0 uses `tfpw/*rank0*.fp8.tffpw` + `rank-cache/rank0of2-*.bin`; Rank 1 uses `tfpw/*rank1*.fp8.tffpw` + `rank-cache/rank1of2-*.bin`, plus `dense-overlay/`, `tables/`, `kit/`, and optional `adapters/` on both nodes. Both top-level `SHA256SUMS.txt` [all `336/336` bundled files] and `kit/tools/verify_kit.sh` [all `223/223` kit files] verify cleanly.)*
2. **Fetch external official Engram shards (`189.1 GiB`):**
   ```bash
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
     model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json \
     --local-dir /srv/models/dsv41-1214-engram
   ```
3. **Clone the companion recipe and deploy with `spark-setup` (Podman default, Docker optional):**
   ```bash
   git clone https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git
   cd DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks
   ./scripts/spark-setup doctor
   ./scripts/spark-setup wizard
   ./scripts/spark-setup download-plan
   ./scripts/spark-setup build-engine
   ./scripts/spark-setup start
   ```

---

## License & Attribution

This package combines upstream **MIT**-licensed model components with **Apache-2.0**-licensed quantization artifacts, lookup tables, runtime cubins, and adapters (see [`NOTICE`](NOTICE)):

- **MIT License:**
  - `dense-overlay/` (`model-vision.safetensors`, tokenizer, config, `encoding/`, `LICENSE`) and `kit/vision/gate_bias_vl.safetensors`: derived from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by **DeepSeek AI** under the **MIT License**.
  - `rank-cache/` (`rank0of2-*.bin`, `rank1of2-*.bin`): dense attention, Lightning Indexer, `lm_head`, and `L20–L22` EXL3 base tensors retain provenance from [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) under the **MIT License** (with `layers.{1,14}.engram.wkv` encoded directly from official DeepSeek FP8 weights into `EXL3 K=5 mul1`, 11 mixed-pack linears converted `F16 → BF16`, and `mtp.2.markov_head` renamed for TensorFold).
  - External Engram shards `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` (not bundled; fetched separately): distributed by **DeepSeek AI** under the **MIT License**.
- **Apache License 2.0:**
  - `tfpw/` (74 Direct-FP8 MoE shards), `tables/` (`pw_fp8_tables.bin` & `pw_v3_tables.bin`), `adapters/` (`adapters/sushi-dsv41-loop-v1/`, `adapters/litetree_dspark_v1.bin` & `.json`), `assets/hero-spec-card.png`, `manifest.json`, `SHA256SUMS.txt`, and companion serving scripts are released under the **Apache License 2.0**.
  - `kit/` AOT/CUDA cubins, RoPE tables, token map, and helper scripts are distributed under **Apache-2.0** and their respective component licenses recorded in `kit/KIT-LICENSES.md` and `kit/LICENSES/`.
- **Engine & Research Acknowledgments:** Built for **TensorFold** (Ash Hart / Bertholomus), inspired vertically by **Antirez / DwarfStar**, using **ExLlamaV3 (turboderp)** on the `~9.2 GiB/rank` active dense/head/`L20–L22` subset, **QuIP# / QTIP** Hadamard + LDLQ + trellis quantization principles, **Meta FAIR E-Means** 4-bit centroid quantization, and **SoloSpec (NVLabs)** insights.

---

## Limitations & Safety Notes

- Requires **2× NVIDIA DGX Spark (GB10, `sm_121`, `128 GiB` UMA each)** connected over Dual-Rail 200 GbE RoCEv2 (single-rail 200 GbE works but was not separately benchmarked). Single-node deployment is not supported for TP2 shards.
- Pair these weights with [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold) tag **`v1214-spark-rc2.4`** and the bundled `tables/pw_fp8_tables.bin` (`0a51fc71…`); mismatched lookup tables fail digest validation (`Tfq3Mismatch`).
- Do **not** load loop adapters trained on earlier DeepSeek-V4.1 checkpoint revisions (such as `1017`) onto `1214` weights — use only the bundled `adapters/sushi-dsv41-loop-v1/`.
- Upgrading the engine tag changes the NVMe Spill v2 compatibility digest and starts a clean per-rank spill directory; restart Rank 0 and Rank 1 together.
- Quantized weights inherit the capabilities, biases, and safety profile of `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
