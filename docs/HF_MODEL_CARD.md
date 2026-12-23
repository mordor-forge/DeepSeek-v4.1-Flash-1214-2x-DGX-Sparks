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
  <img src="assets/hero-spec-card.png" alt="DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark — TensorFold v1214-spark-rc2.9 specifications and verified benchmarks" width="100%" />
  <br />
  <sub><em>Live measurements on <code>2× NVIDIA DGX Spark</code> (GB10, <code>sm_121</code>) running TensorFold <strong><code>v1214-spark-rc2.9</code></strong> with unchanged frozen <code>2.56 bpw</code> Direct-FP8 MoE + <code>EXL3</code> dense weights, zero MoE pruning (<code>router top_p = 1.0</code>), and locked <code>2200 MHz</code> GPU clocks.</em></sub>
</p>

> **Important naming disclosure (`-FP8`):** This repository is named `-FP8` because Blackwell (`sm_121`) Tensor Cores execute **Direct-FP8 (`E4M3`) compute** directly from custom quantized codebooks — **it is not dense 8-bit FP8 weight storage** (dense 8-bit FP8 requires `~514.1 GiB` for the `552B` MoE/dense parameters alone, or `~703.2 GiB` including the `189.12 GiB` Engram tables, exceeding `256 GiB` cluster UMA). Cluster-wide active resident GPU weights total **`~169.0 GiB` across both Tensor Parallel 2 (TP2) ranks (`2 × ~84.5 GiB`/Spark)** covering **`~552B` cluster-wide resident parameters (`~276B`/Spark) = `~2.63 bpw` effective overall** (`169.0 × 2^30 × 8 / 552×10^9 = 2.630 bpw`): **37 MoE layers in custom `2.566 bpw` (`~2.56 bpw`) `TFQ3` (TensorFold 3-bit-class codebook) Direct-FP8 quantization** (`150.59 GiB` cluster / `75.29 GiB`/rank across `504.12B` MoE parameters: `150.59 × 2^30 × 8 / 504.12×10^9 = 2.566 bpw`, upgraded with Meta FAIR E-Means 4-bit centroids on 6 critical `W_down` layers `L18–L19, L35–L38` + uniform 4-bit LDLQ on `L39`) paired with **`EXL3` dense/attention/head + `L20–L22` layers** (`~18.4 GiB` cluster / `~9.2 GiB`/rank active resident GPU memory loaded from `12.98 GiB`/rank pre-built binary rank caches). The **`189.12 GiB`/node** official Engram N-gram lookup tables remain external and are streamed directly from local NVMe from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

Pre-quantized, **zero offline rank-cache build** weight pack (`338` files, **`178.28 GiB`** total across both Tensor Parallel 2 [TP2] ranks) for serving [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (**552B MoE**, asymmetric Causal Encoder-Decoder: `8B` active prefill / `16B` active decode; `40` base layers `L00–L39`, where loop depths `D = 1 / 2 / 3` correspond to `40L / 52L / 64L` layer visits) at **native `1M` context (`1,048,576` tokens)** with **lossless MoE routing (`router top_p = 1.0`)** and **Vision enabled** on **two NVIDIA DGX Spark (GB10, `sm_121`, `128.00 GiB` UMA each)** over Dual-Rail 200 GbE RoCEv2.

- **Companion serving recipe, certified environment manifest & turnkey CLI (`doctor` / `plan` / `wizard` / `fetch` / `build-engine`):** [`mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks) (Apache-2.0)
- **Inference engine fork:** [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold/releases/tag/v1214-spark-rc2.9) tag **`v1214-spark-rc2.9`** (Apache-2.0)

---

## Package Contents (`338` Files, `178.28 GiB` Total — Zero Offline Rank-Cache Build Required)

Because `rank-cache/` ships pre-built, stripped TP2 TensorFold caches alongside `dense-overlay/`, operators can download, verify, build the container image from source, and serve directly with **zero offline `tf-dsv41-rank-cache` build step**.

| Path | Files | Contents | On-Disk Size |
|---|---:|---|---:|
| `tfpw/` | `74` | 37 Direct-FP8 MoE layers (`L00–L19`, `L23–L39` × `rank0`/`rank1`, `.fp8.tffpw`): 384 routed experts + 5-bit fused shared expert (`@384`), `28` base layers at `(2,3)` (2-bit gate/up + 3-bit down), `L15` & `L30` at `(3,3)` (3-bit gate/up + 3-bit down), `L18–L19` & `L35–L38` at `(3,4)` with 4-bit Meta FAIR **E-Means** `W_down`, `L39` at `(3,4)` with 4-bit LDLQ `W_down` | `75.29 GiB`/rank (`150.59 GiB` total) |
| `rank-cache/` | `2` | Pre-built, stripped TP2 TensorFold `EXL3` rank caches (`rank0of2-9734ed35dce522b5b09a.bin` & `rank1of2-d9f67b62d040d8b8d94b.bin`), retaining all `15,543` active dense/attention/indexer/`engram.wkv`/`lm_head`/`L20–L22`/Multi-Token Prediction (MTP) tensors (`~9.2 GiB`/rank active resident GPU footprint — the `3.78 GiB` on-disk delta holds container headers, tensor index tables, alignment padding, and auxiliary/MTP metadata; stripped of `173.4 GiB` total [`~86.7 GiB`/rank] of unused EXL3 MoE experts) | `12.98 GiB`/rank (`25.96 GiB` total) |
| `dense-overlay/` | `21` | Vision encoder (`model-vision.safetensors`, `925.6 MiB`, `266` tensors), `config.json`, `quantization_config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors.index.json`, TensorFold-compatible `chat_template.jinja`, `LICENSE`, `encoding/` (mount read-only as `/model:ro` on both Sparks) | `0.97 GiB` (`~994 MiB`) |
| `kit/` | `225` | `dsv41_token_map.json`, `1M`-context RoPE tables (`rope*.f32`), AOT & CUDA `sm_121` cubins, `vision/gate_bias_vl.safetensors` (`43/43` tensors), and `LICENSES/` | `0.62 GiB` (`~636 MiB`) |
| `adapters/` *(optional)* | `9` | Native `1214` 3-depth recurrence adapter (`adapters/sushi-dsv41-loop-v1/`, `~135.1 MiB` FP32) + `LiteTree-DSpark` BF16 tree rescorer (`adapters/litetree_dspark_v1.bin`, `457.7 KiB` + metadata JSON) | `0.13 GiB` (`~136 MiB`) |
| `tables/` | `2` | `pw_fp8_tables.bin` (`13,328 B`, E-Means 4-bit Direct-E4M3 LUT, `sha256` prefix `0a51fc71…`) + `pw_v3_tables.bin` (`16,384 B`, `K=5` shared-expert LUT, `18f891cf…`) | `< 0.01 GiB` (`~29 KiB`) |
| `assets/` | `1` | `assets/hero-spec-card.png` (`v1214-spark-rc2.9` architecture & verified benchmark overview card) | `< 0.01 GiB` (`~4.4 MiB`) |
| Root metadata | `4` | `README.md`, `NOTICE`, `manifest.json` (`336` payload entries), `SHA256SUMS.txt` (`336` checksum lines) | `< 0.01 GiB` (`~150 KiB`) |
| **Total bundled** | **`338`** | *(Plus `.gitattributes` in git tree)* | **`178.28 GiB`** |

### External Dependency — `189.1 GiB`/Node Official Engram Shards (Not Bundled)

To avoid re-hosting unmodified upstream N-gram tables, fetch the two official Engram shards and index manifest directly from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) onto both Sparks:

- `model-00047-of-00048.safetensors` (`94.56 GiB`)
- `model-00048-of-00048.safetensors` (`94.56 GiB`)
- `model.safetensors.index.json` (index metadata required by TensorFold's Engram loader)

### Split NVMe Disk Provisioning & Exact `128.00 GiB` UMA Closure

- **Per-node steady-state NVMe disk (rank-split, excl. OS, container image, and download cache):**
  - `75.29 GiB` (`tfpw` 1 rank) + `12.98 GiB` (`rank-cache` 1 rank) + `1.72 GiB` (shared `dense-overlay` + `kit` + `adapters` + `tables`) + `189.12 GiB` (external Engram shards `47–48`, `2 × 94.56 GiB`) + `128.00 GiB` (combined `blocks.slab + small.slab` physical NVMe Spill v2 cap — `TF_DS_SPILL_GIB` caps allocated physical stride bytes directly, so the `+15.06%` `512 KiB` block-stride alignment stays *inside* the cap; day-0 allocation is only `20 KiB`) = **`407.12 GiB`/node** (`~407.1 GiB`/node, `~814.2 GiB` cluster-wide; `279.12 GiB`/node / `~558.2 GiB` cluster-wide without NVMe spill).
  - Including the `~15.0 GiB` container image gives **`422.12 GiB`/node** exact (**plan `~425 GiB`/node** upfront minimum with repo/buffer), **`472.12 GiB`/node** (**plan `~475 GiB`/node**) to fill all `128 GiB` spill above TensorFold's compiled `50 GiB` free-space floor, **`522.12 GiB`/node** (**plan `~525 GiB`/node**) if setting `SPILL_MIN_FREE_GIB="100"` (`./scripts/spark-setup wizard --spill-min-free-gib 100`), and **`906.12 GiB`/node** (**plan `~910 GiB`/node**) to fill a `512 GiB` spill cap while keeping `100 GiB` free. If downloading both ranks to Head before syncing Rank 1 to Worker and pruning Rank-1-only files (`88.28 GiB`), allow **`495.4 GiB` peak on Head excluding image / `510.4 GiB` exact (plan `~513 GiB` including image and repo/buffer)**.
- **Exact `128.00 GiB` per-node UMA closure (`v1214-spark-rc2.5`–`rc2.9`, `1M` ctx, `1.5M` KV pool, recipe wrappers `ENGINE_NCCL_TRIM=1` + `ENGINE_MALLOC_TUNING=1`, container flag `TF_DS_VISION_DP2=1`):**
  - `6.31 GiB` hardware-reserved (`121.69 GiB` Linux-visible `MemTotal`)
  - `+ 94.46 GiB` symmetric non-ViT TensorFold CUDA startup (`84.50 GiB` active resident weights [`75.29` Direct-FP8 MoE + `~9.2` active EXL3 dense/head/`L20–L22` loaded from `12.98 GiB` on-disk `rank-cache`] + `1.30 GiB` `1,572,864`-token MLA KV pool [`890 B/tok`] + `5.20 GiB` activation arena + `3.46 GiB` non-ViT CUDA runtime/graphs/MTP/staging)
  - `+ 1.65 GiB` 32-layer ViT tower (`925.6 MiB` `model-vision.safetensors` + workspace & async pinned staging) on **Rank 0 (always)** and **Rank 1 (`TF_DS_VISION_DP2=1`, `0.00 GiB` when `=0`)** → `= 96.11 GiB`/rank symmetric CUDA startup with 2-GPU Vision DP2 active
  - `+ 7.55 GiB` (Rank 0) / `8.52 GiB` (Rank 1) Linux OS/host + trimmed NCCL shmem (`244 MiB`/Spark, down from `1,353.4 MiB`)
  - `+ 18.03 GiB` (Rank 0) / `17.06 GiB` (Rank 1) **clean idle `MemAvailable`** (pre-allocation, before the on-demand `4 GiB` prompt cache and `0.25 GiB` Rank 0 Vision LRU grow) = **`128.00 GiB` exact** (`0.00 GiB` residual; with all 18 `rc2.5` flags OFF [`DP2=0`], clean idle is **`17.91 / 18.71 GiB`** — Rank 0 OS/host shifts `+0.12 GiB` to `7.67 GiB` from live host variance while Rank 1 closes `6.31 + 94.46 + 0.00 + 8.52 + 18.71 = 128.00 GiB`, matching `rc2.4`'s `17.95 / 18.77 GiB`).
  - Under peak stress in the `rc2.5` 17-suite certification battery (incl. `4× 36.2K` concurrent long-context KV slab + `128K` cold prefill + `17× 1080p` 2-GPU Vision DP2), `MemAvailable` remains **`11.51 GiB` (Rank 0) / `11.00 GiB` (Rank 1)** — **`2.2×` the `5.0 GiB` safety floor (`+6.0 GiB` headroom)** (vs `11.74 / 12.49 GiB` with 18 `rc2.5` flags OFF), and after the `rc2.9` `73.2 min` 4-agent soak (`505.3K` peak single-stream context, full `4 GiB` RAM prefix cache populated) post-soak `MemAvailable` stays **`10.21 GiB` (Rank 0) / `10.13 GiB` (Rank 1)** (**`>2.0×` the `5.0 GiB` floor**). Day-0 `rc2.6` chunk-slab metadata RSS is negligible (`~0 MiB`), growing to `~356 MiB`/rank at full `128 GiB` spill population or `~1.09 GiB`/rank at full `512 GiB` spill population — staying well above the `5.0 GiB` safety floor.

---

## Verified Live Measurements (`2× DGX Spark GB10`, Dual-Rail 200 GbE RoCEv2, `2200 MHz` GPU Cap)

All direct hardware numbers below are measured live on `2× DGX Spark GB10` over Dual-Rail 200 GbE RoCEv2 (`context = 1,048,576`, KV pool `1,572,864`, `4 GiB` RAM prefix cache, `128 GiB` NVMe Spill v2 default, lossless MoE `router top_p = 1.0`, `TF_DS_VISION = 1`). `v1214-spark-rc2.9` DSML streaming/SSE/repetition hardening & `240K` KV fidelity certification is listed separately from `v1214-spark-rc2.8` grammar-aware MTP & 80-register Direct-FP8 MoE certification, `v1214-spark-rc2.7` constrained-decoding/`logprobs`/ABI certification, `v1214-spark-rc2.6` chunk-slab storage-backend benchmarks, `v1214-spark-rc2.5` matched `reps=3` A/B compute benchmarks, `v1214-spark-rc2.4` UMA/hardening checks, `v1214-spark-rc2.3` direct unbuffered SSE (`read1(4096)`) micro-benchmarks, `v1214-spark-rc2.1` `T = 0.7` sweeps, and historical pre-E-Means smoke checks.

### 0. `v1214-spark-rc2.9` DSML Streaming Hold-Cap, Route-Safe OpenAI SSE Keepalive & Repetition Circuit Breaker (Unchanged Frozen Weights)

Drop-in server/host hardening release on top of `v1214-spark-rc2.8` (**zero changes** to weights, CUDA `.cu` kernels, fatbins, or static `18.03 / 17.06 GiB` clean idle UMA; all 3 new flags default to `0`/OFF in the compiled binary for bit-exact `rc2.8` fallback and are enabled by default in the companion recipe), verified live on `2× DGX Spark` (`GB10 sm_121`, locked `2200 MHz` clocks):

- **Bounded DSML stream hold-cap (`TF_SERVER_DSML_HOLD_MAX_BYTES=131072`) & route-safe OpenAI SSE keepalive (`TF_SERVER_SSE_DATA_KEEPALIVE_S=15`):** Closes all indefinite DSML parser hold paths when an unclosed or malformed `<｜DSML｜` (DeepSeek Markup Language) tool-call block stalls output, failing open strictly above `N` bytes on UTF-8 boundaries to visible `content` without losing or duplicating bytes while recovering cleanly for subsequent valid DSML blocks (a stress test overriding `TF_SERVER_DSML_HOLD_MAX_BYTES=4096` and `TF_SERVER_SSE_DATA_KEEPALIVE_S=2` emitted `9` mid-hold `2.0 s` heartbeats, tripped fail-open at `4,099 B` [`20.7 s`, `28.2 s` before EOF], flushed the held buffer, and streamed all `10,519 B` total valid UTF-8 cleanly through EOF). On `/v1/chat/completions`, emits valid empty-delta `chat.completion.chunk` Server-Sent Events (SSE) JSON heartbeats every `15 s` (`[15.02, 30.02, 45.02] s` live on a `181.3K`-token prefill, `0` parse errors) so strict OpenAI/agent-harness stream clients never hit idle timeouts during long prefills or holds, while keeping `/v1/completions`, `/v1/responses`, and `/v1/messages` cleanly isolated (`0` leaked chat chunks; setting `TF_SERVER_SSE_DATA_KEEPALIVE_S=0` restores legacy `: ping\n\n` SSE comments at `25.1 s`).
- **Zero-allocation token-cycle repetition circuit breaker (`TF_DS_REP_GUARD=1`, recipe-wired `TF_DS_REP_GUARD_MIN_TOKENS=192`, `TF_DS_REP_GUARD_MIN_REPS=8`):** Inspects strictly committed accepted output token IDs (`period p ∈ [1..64]`, `p = 1` floor `max(64, min_reps)` tokens, `p >= 2` floor `max(min_tokens, min_reps × p)` tokens) and **automatically bypasses both grammar-constrained (`json_schema`, `json_object`, `guided_regex`, `guided_choice`) and logit-controlled (`allowed_token_ids`, `logit_bias`, and TensorFold's `soareverix` weighted-choice prior object) requests** so valid repetitive JSON arrays and logit-steered loops never false-trigger or fail closed. Verified at **`0` false positives across `1,463,456` archived real tokens** (`951` multi-agent & reasoning/coding outputs) + `460` adversarial unconstrained tokens (`7` prompts), **`50/50` exact live `json_schema @ 2048` (`0` trips, `37.77 s`)** + `[0]*120` constrained JSON (`0` trips), **`9/9` offline** (`p = 1..8`, `64–204` tok post-onset, where the real `p = 4` trace had a `12`-tok noisy prelude before `192` continuous cycle tokens = `204` tok from first tag) & **`5/5` live** degenerate loop catches (`p = 3` `</br>` & `p = 4` `</<bash>`, tripping at exact `192` tokens in **`1.84–4.29 s`**, `finish_reason="length"`), **`3/3` bit-exact `bs=4` concurrent isolation**, **`10/10` bit-exact `T = 0` parity** up to `204.8K` context with all 3 `rc2.9` flags OFF or ON, and flat decode throughput (`reps=3` medians at `2200 MHz`: deterministic single-token `M=1` [`bs=1`, speculative drafting off `draft=false`] `46.28 tok/s`, `−0.09%` vs `rc2.8` [`46.32`] / `−0.24%` vs same-binary all-3-`rc2.9`-flags-OFF [`46.39`]; all `8` `bs=1` `ms/round` medians within `−0.89%..+0.47%`).
- **`240K`-context KV & chunk-slab NVMe disk-restore fidelity proof:** Deterministic `T = 0` audit at `239.8K` (main) and `241.7K` (extended tail) context confirmed **`0.0` logprob drift (`256/256` exact tokens, `1,280/1,280` top-5 logprobs per comparison)** across prefill-only cache restore (`TF_DS_DECODE_CACHE_COMMIT=0`), cold 3FS-inspired chunk-slab NVMe disk restore (`239,616` tokens restored from disk, `0` CRC errors), `TF_DS_INDEX_SCORE_U32=0` vs `1`, and `draft=true` vs `false`.
- **Live 4-agent multi-turn soak (`1` lead + `3` parallel subagents in a multi-agent coding/audit harness, `effort=high`, `40L`):** Completed **`232/232` natural `finish=stop` tool-calling/reasoning turns** (`73.2 min` wall clock), peaking at **`505.3K` single-stream live context tokens** (`51.41M` total prompt tokens at **`98.18%`** prefix-cache hit rate, `454.3K` output tokens, `72.1%` MTP accept rate), writing `199 KiB` of synthesized codebase audit reports (`458` exact `file:line` citations) with **`0` `TF_DS_REP_GUARD` false positives, `0` DSML hold stalls, `0` HTTP 4xx/5xx, `0` CRCs/OOMs**, and **`10.21 / 10.13 GiB` post-soak `MemAvailable` (Rank 0 / Rank 1)** (`9.58 / 10.73 W` idle GPU board power via `nvidia-smi`).

### 0a. Carried-Forward `v1214-spark-rc2.8` Grammar-Aware MTP Speculative Decoding & 80-Register Direct-FP8 MoE Decode Kernels (Unchanged Frozen Weights)

Drop-in engine release on top of `v1214-spark-rc2.7` (**zero changes** to weights, static UMA footprint [`18.03 / 17.06 GiB` clean idle carried forward from `rc2.5`; default-ON `rc2.8` measured `18.1–18.3 / 17.6–17.7 GiB` idle at boot within live host OS page-cache variance], or `rc2.6` chunk-slab NVMe spill defaults; all 3 new flags default to OFF in the compiled binary with `66/66` byte-identical baseline Direct-FP8 CUDA kernels + `2` new opt-in kernels = `68` entries in `dsv41_tfq3.fatbin`), verified live on `2× DGX Spark` (`GB10 sm_121`, locked `2200 MHz` clocks):

- **Grammar-aware Multi-Token Prediction (MTP) speculative decoding (`TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`):** In `v1214-spark-rc2.7`, constrained requests fell back internally to single-token (`1 tok/step`, `~45.7 tok/s` at `bs=1`) decode even when server-level MTP drafting was active. `v1214-spark-rc2.8` replaces that single-token fallback with a zero-allocation rollbackable grammar cursor and exact constrained window verifier, accelerating structured outputs at **`100%` bit-exact `draft=true == draft=false` output** (where `draft` is TensorFold's per-request speculative toggle). The constrained throughput medians below measure the **combined default-ON `v1214-spark-rc2.8` stack** (`TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`, `TF_DS_TFQ3_FP8_GU_OPT=1`; `reps=3` medians on live `2× DGX Spark`, `T = 0`, `thinking=off`, `max_tokens=1024`, vs `v1214-spark-rc2.7`):
  - **`json_object`:** `bs=1` `45.71 →` **`120.95 tok/s` (`2.65×`**, draft accept rate `93.4%`, in-engine mask `p99 = 0.202 ms` at `draft=true`) · `bs=4` agg `109.92 →` **`201.49 tok/s` (`50.4`/stream vs `27.5`/stream, `1.83×`)** (`3/3` valid, `draft=true == draft=false` bit-exact). *(On `rc2.7`, `bs=4` `json_object` `109.92` & `json_schema` `110.98` trail `guided_regex`'s `139.14` because `json_object`/`json_schema` completions have uneven lengths across the 4 concurrent streams, causing batch-tail straggling once shorter streams finish.)*
  - **`json_schema`:** `bs=1` `45.71 →` **`98.82 tok/s` (`2.16×`**, draft accept rate `84.6%`, `p99` mask `0.198 ms`) · `bs=4` agg `110.98 →` **`173.97 tok/s` (`43.5`/stream vs `27.7`/stream, `1.57×`)** (`3/3` valid, `draft=true == draft=false` bit-exact; `nsys` GPU profile of a `226`-tok `json_schema` reply drops wall time `5.185 → 2.328 s` [`2.23×`], rounds `225 → 54` [`4.17×`], and kernel launches `279,225 → 73,332` [`3.81×`]).
  - **`guided_regex`:** `bs=1` `45.69 →` **`113.20 tok/s` (`2.48×`**, draft accept rate `88.6%`, `p99` mask `0.080 ms`) · `bs=4` agg `139.14 →` **`199.41 tok/s` (`49.9`/stream vs `34.8`/stream, `1.43×`)** (`3/3` valid, `draft=true == draft=false` bit-exact; setting `TF_DS_GRAMMAR_SPEC_PRUNE=0` acts as a verified kill-switch retaining `99.3%` of the 6-cell constrained throughput gain, while `PRUNE=1` adds `+4.17%` on tight `guided_regex bs=1` with all `3/3` reps strictly faster).
  - **Adversarial 50-prompt JSON-schema suite (`max_tokens=2048`, `T=0`):** **`50/50` valid (`100%`), `50/50` bit-exact `draft=true == draft=false`**, `0` dead-ends, `0` `\uXXXX` escape-bypass hacks, draft accept rate `76.6%` (`2,005 / 2,619` drafted accepted), cutting total wall time **`68.50 → 37.67 s` (`1.82×` faster)**.
  - **Isolated `json_object` mask latency rerun (`bs=1`, `40L`, `T=0`, `draft=false`, `thinking=off`, `max_tokens=256`, `n = 8` paired requests):** In-engine mask latency `p50 = 0.029 ms` / **`p99 = 0.358 ms`** (`max = 0.358 ms`, `< 0.50 ms` gate PASS).
- **Isolated 80-register Direct-FP8 MoE gate/up CUDA kernels (`TF_DS_TFQ3_FP8_GU_OPT=1`, `0` spills/stack/local, must match identically on both Tensor Parallel 2 [TP2] ranks):** Cuts register pressure in TensorFold's Direct-FP8 MoE gate/up decode kernels from **`128 → 80` registers/thread** (`33.3% → 50.0%` GB10 SM occupancy, `2 → 3` thread blocks/SM) while remaining bit-exact in standalone GB10 kernel verification (`2,172/2,172` cases across all odd tails & bit-widths, `0` mismatched bytes vs serial FP64 oracle):
  - In isolated same-binary A/B testing (`GU_OPT=1` vs `GU_OPT=0`, `6` unconstrained workloads × `3` reps with identical per-rep cache-busting prefix salts, `max_tokens=256–512`, `T = 0` & `0.7`; `%` deltas from unrounded medians), wins **`18/18` paired trials** (one-sided exact sign test `p = 3.8×10^-6`; two-sided `7.6×10^-6`): single-token `M=1` (`bs=1, draft=false`, token batch dim `M=1`) `45.99 → 46.30 tok/s` (`+0.68%`) and `bs=4` (`draft=true`) agg `135.56 → 137.22 tok/s` (`33.9 → 34.3`/stream, `+1.23%`). In default-ON `v1214-spark-rc2.8` vs `v1214-spark-rc2.7`: single-token `M=1` (`bs=1, draft=false`) `45.85 → 46.32 tok/s` (`+1.01%`), unconstrained JSON-prompt `bs=1 draft=false` `45.93 → 46.38 tok/s` (`+0.99%`), and unconstrained `bs=4` (`draft=true`) agg `135.26 → 138.00 tok/s` (`33.8 → 34.5`/stream, `+2.03%`).
  - `nsys` GPU profiling confirms **`−2.85%`/call (`bs=1`) to `−6.23%`/call (`bs=4`, where gate/up is `~33%` of decode GPU time, matching the `~1–2%` end-to-end gain)** and **`197–211 GB/s`** sustained at pure `M=1` (`88–94%` of GB10's `~225 GB/s` practical LPDDR5X ceiling, measured `216–226 GB/s`). *(With `GRAMMAR_SPEC=1, PRUNE=1, GU_OPT=0` alone, `bs=4` structured decode ran `191.1 / 161.4 / 194.8 agg tok/s` [`±9–13 tok/s` run-to-run straggler spread], vs `201.5 / 174.0 / 199.4` in the default-ON `rc2.8` stack above with `GU_OPT=1` active.)*
- **Full lossless parity, edge safety & deterministic intelligence check (default-ON `v1214-spark-rc2.8`):**
  - **`10/10` bit-exact `T=0` token parity** vs `rc2.7` across `40L/52L/64L`, `bs=4`, and `12.8K / 51.2K / 204.8K` context (`16.11 / 15.38 GiB` UMA at `204.8K`, `0` chunk-slab NVMe spill CRC errors); **`75/75`** exact top-1 prompt agreement vs `rc2.6`.
  - **`4/4` thinking-boundary** + **`6/6` grammar-edge** (incl. TensorFold's `soareverix` weighted-choice prior object and seeded `T=0.7` `json_schema`) bit-exact `draft=true == draft=false`; **`12/12`** fail-closed truncation (`HTTP 500`) + **`5/5`** accepting-state `logit_bias` cases terminate at exact `max_tokens` with zero overshoot; mixed `bs=4` (`json_schema` + `guided_regex` + `2` unconstrained) **`4/4` exact** with `1,024`-tok prefix reuse (`0` cache poisoning); **`23/23`** live OpenAI `logprobs` checks (`24/24` incl. FP64 `0.0`-err full-logit verification; `logprobs=true` + `thinking=on` intentionally keeps `draft=false` to guarantee `0.0`-err forced-`</think>` budget-override `logprobs`).
  - **Offline-graded deterministic intelligence check (fixed `45`-item regression suite at `bs=4`, `T=0`, `40L`, default thinking enabled — distinct from Section 2's `T=0.7` slices: `15` AIME 2024/2025, `15` GPQA Diamond, `15` LiveCodeBench v6):** **`40/45` (`88.9%`: `15/15` math, `13/15` science, `12/15` coding)** across `125,548` tokens at **`140.4 agg tok/s`** (`35.1`/stream), matching `v1214-spark-rc2.7` on **`45/45` pass/fail verdicts and `45/45` exact per-item token counts**.

### 0b. Carried-Forward `v1214-spark-rc2.7` Native Full-Vocabulary Constrained Decoding, OpenAI `logprobs` & Default-OFF Patch/Trace ABI (Unchanged Frozen Weights)

Drop-in engine release on top of `v1214-spark-rc2.6` (**zero changes** to weights, CUDA compute kernels, recipe chunk-slab NVMe spill defaults, or `18.03 / 17.06 GiB` clean idle UMA), verified live on `2× DGX Spark` (`GB10 sm_121`, locked `2200 MHz` clocks):

- **Zero-regression core (Weight-Space Patching [`TF_DS_WSP_*`] unset & zero-delta `WSPP0001` `noop.wsp` patch):** **`rc2.7` (`TF_DS_WSP_*` unset) vs `v1214-spark-rc2.6`:** `5/5` `bs=1` `draft=true` parity probes bit-exact (`40–160` tok, `n=1` spot check, `rc2.7` vs `rc2.6`: `4` greedy `T = 0` [`96`-tok code `113.7 vs 118.8`, `160`-tok math-think `107.1 vs 105.1`, `40`-tok prose `66.6 vs 66.6`, `96`-tok general `55.6 vs 55.6`] + `1` seeded `T = 1.0` [`96`-tok `58.8 vs 58.2 tok/s`], **5-probe mean ratio `0.9972×`** [`−0.28%`, short-window run jitter on unchanged compute kernels]; `4`-greedy mean `0.9939×`) + **`75/75` exact top-1 match** on single-step full-vocabulary prompts; **`rc2.7` zero-delta `WSPP0001` identity patch (`noop.wsp`) vs `TF_DS_WSP_*` unset:** **`0.0` max abs diff across all `75 × 129,280 = 9,696,000` FP32 logits**, per-request response telemetry field `logit_mask_ms` omitted when unconstrained, and chunk-slab NVMe spill coexistence verified on a `16,216`-token prompt (`4.566 s` cold → `0.327 s` warm RAM [`15,872` cached, `14.0×` faster]; cross-restart NVMe spill restore Time To First Token [TTFT] `0.514 s` [`8.9×`], `0` CRC errors).
- **Native full-vocabulary (`129,280`-token) constrained decoding & `logprobs` (per-request API fields, no env toggle required):** Supports OpenAI-compatible `response_format` (`json_object`, `json_schema`), `guided_regex`, `guided_choice`, `allowed_token_ids`, `logit_bias`, TensorFold's custom `soareverix` JSON object (weighted-choice / per-step logit priors; schema in `Gdetrane/TensorFold` `zig/src/server/fields.zig`), and accepted-path FP64-accurate `logprobs`/`top_logprobs` (`1..20`) across `/v1/chat/completions`, Server-Sent Events (SSE), and `/v1/completions` (activates cleanly after `</think>` when thinking is enabled; in `rc2.7`, constrained requests accepted `draft=true` cleanly by falling back internally to single-token `1 tok/step` decode while `logprobs`-only ran active MTP — upgraded to full multi-token grammar-aware MTP speculation in `rc2.8` above; intentional fail-closed note: hitting `max_tokens` before a constrained JSON document closes returns `HTTP 500` on non-streaming requests or emits an in-stream SSE `error` payload and closes when `stream=true`, rather than returning truncated JSON — size `max_tokens` generously or handle client `500` retries):
  - **`logprobs` & API contract (`24/24` PASS):** `11` API/accuracy/hook checks (exact IEEE-754 `0.0` max error vs host FP64 reference `log_softmax` over identical FP32 logits across top-20), `5` `draft=true == draft=false` parity checks (active MTP on `logprobs`; safe single-token fallback parity on `json_object`, `guided_regex`, `logit_bias`, and TensorFold's `soareverix` weighted-choice prior object), `1` fail-closed incomplete-JSON check (`max_tokens=1`), and `7` negative `HTTP 400` validation checks (`11 + 5 + 1 + 7 = 24`).
  - **`json_object` mask latency (`bs=1`, `40L`, `T = 0`, `draft=false`, `thinking=off`, `max_tokens=256`, `n = 8` paired requests):** In-engine mask latency `p50 = 0.030 ms`, **`p99 = 0.371 ms`** (`max = 0.375 ms`); paired Time Per Output Token (TPOT) median delta **`+0.074 ms`** (`max = +0.179 ms` across `n = 8` pairs; unconstrained `p50 = 21.877 ms` vs constrained `21.959 ms` [difference of group medians `+0.082 ms`]; `draft=false` isolates single-token decode latency at `~45.7 tok/s` — see Section 0a above for `rc2.8` multi-token `draft=true` constrained throughput and `json_schema`/`guided_regex` mask latency).
  - **Adversarial JSON / schema compliance (`5` buckets × `10` prompts: chatty JSON, thinking + schema, strict nested, escaping/unicode, regex/choice):** **`49/50 @ 1024` tok · `50/50 (100%) @ 2048` tok** (`0` mid-generation dead-ends, `0` `\uXXXX` escape-bypass hacks; the 1 miss at `1024` tok hit `max_tokens` on a verbose valid JSON prefix and failed closed with `HTTP 500` [non-streaming], then finished cleanly in `1,235` tok at `2048`).
  - **Live full-vocabulary verifier-guided decoding (`6×6` Sudoku, `n = 35` paired, `T = 0.7`, exact two-sided McNemar tests):** An external legal-move verifier steers each turn via `allowed_token_ids` + `logit_bias` (`in-engine mask p99 = 0.074 ms`, cheaper than `json_object` pushdown automaton [PDA] grammar masking) — eliminating prose-preamble starvation compared to a separate HTTP-only best-of-5 (`K=5`) text-sample reranking baseline without logit masking (`35/35 → 0/35` starved, `p = 5.82e-11`) and invalid moves compared to a separate unguided `K=1` LM-only baseline (`35/35` failed on invalid first moves → **`0/851` illegal moves** across 35 puzzles), lifting solves from `0/35` (both unguided baselines) to **`10/35` (`28.6%`, `p = 0.00195`)** (no statistically significant difference vs the `14/35` standalone legal-move rollout verifier [random tie-breaks], `p = 0.45`, while solving `6` puzzles the verifier alone missed).
- **Default-OFF Weight-Space Patching (`WSPP0001`/`WSPT0001`) research ABI:** Optional checksummed binary weight-patch loader (`TF_DS_WSP_PATCH`, routed MoE expert slots `0..383` only while preserving fused shared-expert slot `384`; mount at the same container path on both Sparks) and bounded Rank 0 activation/routing tracer (`TF_DS_WSP_DUMP`; schema, encoder & unit tests live in `Gdetrane/TensorFold` `scripts/wsp/patch_format.py` and `zig/src/families/dsv41/wsp.zig`); zero runtime overhead when unset.

### 1. Carried-Forward `v1214-spark-rc2.6` DeepSeek 3FS-Inspired Chunk-Slab NVMe Spill Backend (Unchanged Frozen Weights)

Drop-in storage-backend upgrade within NVMe Spill v2 (replacing the legacy per-block POSIX file backend when `TF_DS_SPILL_CHUNK_ENGINE=1`; **zero changes** to CUDA kernels, compute math, or weights; **`108/108` (`0` mismatches)** `T = 0` SHA-256 bit-exact parity vs `v1214-spark-rc2.5` across base, warm, and `drop_caches=3` cold restores on `2× DGX Spark` at locked `2200 MHz` clocks):

- **Standalone `O_DIRECT` cold-restore micro-benchmark (`336K`: `656` blocks [`285.1 MiB`] + `13.8 MiB` auxiliary state slab [`small.slab`] = `298.9 MiB`, mean of 2 counterbalanced rounds × 7 = `14` cold restores/arm, excl. HTTP/GPU replay):** Legacy POSIX `80.40 ms` (`3.63 GiB/s`, bare-metal 4-thread `pread`) → Chunk + raw Linux kernel AIO **`40.69 ms` on bare-metal host (`≈7.17 GiB/s`, `1.98×`)** / **`44.50 ms` under default Podman seccomp (`≈6.56 GiB/s`, `1.81×`, `0` `pread` fallbacks; both vs bare-metal legacy POSIX)**; `8 GiB` single-writer durable write population (per-checkpoint `fdatasync` + WAL sync across `128` checkpoints) `2.66×` faster (`115.5 → 43.5 s`).
- **Standalone boot recovery & scaling (`reps=5` medians; `100%` checkpoints recovered; metadata checkpoint [`meta.ckpt`] read cold via `POSIX_FADV_DONTNEED`):** `100K` blocks (`1,000` prefix checkpoints) **`14.4×` faster** (`936.0 ms` / `162.7 MiB` RSS warm-dcache POSIX → `65.1 ms` / `141.4 MiB` RSS [`−13.1%` RAM]); `128 GiB` block-slab scale (`262K` blocks / `1,024` checkpoints) recovers in **`191.5 ms`** (`356.1 MiB` RSS); full **`512 GiB` physical block-slab scale (`1,048,576` [`1.05M`] `512 KiB` block slots / `4,096` sparse checkpoints)** cold-recovers in **`988.3 ms`** (`1.09 GiB` host RSS/rank, full in-memory prefix-trie rebuild). On-demand group `fallocate` uses **`20 KiB` on day 0**; `TF_DS_SPILL_GIB` caps **combined** `blocks.slab + small.slab` physical stride bytes (`512 KiB` per `445.0 KiB` block = `+15.06%` alignment overhead *inside* the cap).
- **Standalone concurrent `60 s` churn (`16 GiB` cap, `4` readers, unrounded ratios):** Write commits **`3.10×` faster** (`p50 / p99`: `155.94 / 172.17 → 50.24 / 61.93 ms`, `383 → 1,093` commits = `6.4 → 18.2 commits/s`, `2.85×` commit throughput); non-blocking foreground spill-enqueue latency `p99 = 1.94 ms` (`0` foreground disk-I/O stalls).
- **Live `2× DGX Spark` 552B TP2 matched controls (same test suite & hardware across all 6 configurations: `rc2.5` legacy, `rc2.6` default-OFF, `128 GiB` Full, `128 GiB` AIO-off, `128 GiB` compact-off, `512 GiB` Full):**
  - **In-engine `90K` (`89,088` cached tok, `n=2` cold restores) cold NVMe restore-wait (`drop_caches=3`, excl. GPU tail replay/HTTP; total live cold HTTP TTFT at `8K/45K/90K` [`~198–512`-tok uncached tails] was `293/316/454 ms` [`512 GiB`] vs `295/321/458 ms` [`rc2.5`]; cf. Table 1a's `1,113 ms` legacy cold-restart end-to-end TTFT at `18.3K` which includes post-restart warmup + longer tail prefill):** Legacy `rc2.5` `24.76 ms` (default-OFF `rc2.6`: `25.49 ms`) → Chunk + AIO **`21.94 ms`** at `128 GiB` (**`−11.4%`**), **`21.51 ms`** at `512 GiB` (**`−13.1%`**), and **`21.13 ms`** with compaction off at `128 GiB` (**`−14.7%`**); stripping AIO (`TF_DS_SPILL_CHUNK_AIO=0`, `128 GiB`) regresses to `25.88 ms` (**`+18.0%`** vs `21.94 ms` `128 GiB` Chunk+AIO, `+4.5%` slower than legacy). *(At `90K`, GPU tail prefill + HTTP takes `~432 ms`, so NVMe restore is `~4.7%` of cold HTTP TTFT.)*
  - **Matched live decode, contended `bs=4` Inter-Token Latency (ITL) & UMA (all 6 configs on identical prompts):** Stochastic prose decode (`T=1.0`, `top_p=0.95`, `top_k=20`, `256` tok, `reps=2` med): `bs=1 / bs=4` agg `66.6 / 135.8` (`rc2.5`) & `71.0 / 137.7` (`rc2.6` OFF) → **`71.1 / 136.3`** (`128 GiB`) and **`71.1 / 137.3 tok/s`** (`512 GiB`; `AIO=0` `66.4 / 136.1`, `COMPACT=0` `68.7 / 136.4` — `rc2.6` OFF vs ON matches within `0.1 tok/s` at `bs=1` and within `~1.0%` at `bs=4`, and the `66.4–71.1` `bs=1` spread across the 6 configs reflects normal stochastic `T=1.0` draft-acceptance variance across `reps=2` on identical compute paths). Contended `bs=4` worst max ITL (`45K` cold spill joiner / `32K` cold prefill joiner, `< 500 ms` SLA — heavier than Table 1a's `16K`/`32K` check): `436.3 / 450.4 ms` (`rc2.5`) & `439.1 / 459.2 ms` (`rc2.6` OFF) → **`444.6 / 457.7 ms`** (`128 GiB`), **`445.3 / 462.0 ms`** (`512 GiB`), `440.9 / 457.7 ms` (`AIO=0`), `440.2 / 462.4 ms` (`COMPACT=0`) — all 6 PASS (`< 500 ms`, `+7–12 ms` vs legacy POSIX). Post-run `MemAvailable` (Rank 0 / Rank 1) at light spill occupancy: `17.18 / 16.41 GiB` (`rc2.5`) → **`17.12 / 16.37 GiB`** (`128 GiB`) and **`17.13 / 16.36 GiB`** (`512 GiB`; continuous `250 ms` watchdog min across all 6 configs `17.10 / 16.34 GiB`).
- **Standalone adversarial fault-injection harness (`0` failures):** `200/200` WAL byte cuts & bit flips, `2/2` compaction crash cuts, `2/2` raw payload corruptions caught by ARM64 hardware CRC32X, `256/256` 50%-fragmented compaction survivors (`640 MiB` reclaimed), `20,640` stalled concurrent pinned reads (`0` silent corruptions, `0` UAF), and `50/50` abrupt crash/restart boundary cycles (in-harness ungraceful store close/reopen around `fdatasync`).
- **Multi-day `512 GiB` cap guidance:** Keep the `128 GiB` default on `1 TB` Sparks (or if disabling the chunk engine via `TF_DS_SPILL_CHUNK_ENGINE=0`, since legacy POSIX per-block files exceed `1M` inodes and incur multi-minute cold boot scans at `512 GiB` — the companion recipe rejects `NVME_SPILL_GIB > 128` when `TF_DS_SPILL_CHUNK_ENGINE=0`, and setting `NVME_SPILL_GIB="0"` in `scripts/config.env` cleanly removes all spill mounts and residual spill env flags); on `4 TB` Sparks, set `NVME_SPILL_GIB="512"` and `SPILL_MIN_FREE_GIB="100"` in `scripts/config.env` (or pass `./scripts/spark-setup start --spill-gib 512 --spill-min-free-gib 100`, wiring `--spill-gib 512`, `--spill-min-free-gib 100`, `TF_DS_SPILL_GIB=512`, and `TF_DS_SPILL_MIN_FREE_GIB=100` symmetrically) ONLY alongside `TF_DS_SPILL_CHUNK_ENGINE=1`.

### 1a. Carried-Forward `v1214-spark-rc2.5` Blackwell `sm_121`, Algorithmic & 2-GPU Vision DP2 Speedups (Unchanged Frozen Weights)

Measured live on the same `v1214-spark-rc2.5` binary with **18 `rc2.5` flags OFF** (all carried-forward `rc2.4`, `1M`, Vision, speculative decoding — **Keyed Gumbel Hedge** [distribution-exact counter-keyed Gumbel tree drafting], **INT8 Markov** [per-row symmetric INT8 Tensor-Core MTP draft scorer], and opt-in `LiteTree-DSpark` — flags remain ON) vs **all 18 `rc2.5` flags ON** (`reps=3` medians, locked `2200 MHz` clocks, `17/17` functional & correctness suites PASS, `4/4` `T = 0` golden SHA-256 bit-exact parity; decode `%` deltas are from unrounded medians and report aggregate `tok/s`):

| Workload / Suite (`v1214-spark-rc2.5`, `reps=3` med) | 18 `rc2.5` Flags OFF (`rc2.4`-equiv.) | **`v1214-spark-rc2.5` (18 Flags ON)** | Verified Delta (ON vs OFF) |
|---|---:|---:|---|
| **`17× 1080p` Cold Vision TTFT** (`bs=1`, 8-bit PNGs, `16,509` tok, `cached=0`) | `23,465 ms` (`23.5 s`) | **`14,250 ms` (`14.3 s`)** | **`−9,215 ms` (`−39.3%`, `1.65×` faster)** via 2-GPU Vision DP2 + async prep |
| **`17× 1080p` Warm Vision Replay** (`bs=1`, `15,872` cached tok) | `1,539.2 ms` | `1,547.6 ms` | `+8.4 ms` (`+0.5%`, parity) |
| **Cold Prefill `128K`** (`~142.9K` natural-corpus tok, `cached=0`) | `3,633.8 tok/s` (`39,315 ms`) | **`3,734.3 tok/s` (`38,257 ms`)** | **`+2.77%` (`−1,058 ms`)** *(natural corpus; see Table 2 for `rc2.1` `131K` synthetic NIAH)* |
| **Cold Prefill `46.5K`** (`~51.9K` tok, `cached=0`) | `3,691.9 tok/s` (`14,065 ms`) | **`3,763.6 tok/s` (`13,811 ms`)** | **`+1.94%` (`−254 ms`)** |
| **Cold Prefill `32K`** (`~36.6K` tok, `cached=0`) | `3,697.0 tok/s` (`9,914 ms`) | **`3,764.9 tok/s` (`9,727 ms`)** | **`+1.84%` (`−187 ms`)** |
| **Cold Prefill `8K`** (`~9.2K` tok, `cached=0`) | `3,418.7 tok/s` (`2,676 ms`) | **`3,478.8 tok/s` (`2,630 ms`)** | **`+1.76%` (`−46 ms`)** |
| **Cold Prefill `2K`** (`~2.3K` tok, `cached=0`) | `2,762.7 tok/s` (`836.1 ms`) | `2,732.3 tok/s` (`844.6 ms`) | `−1.10%` (`+8.5 ms`; `+0.97%` vs `rc2.4` binary `2,706.0 tok/s`) |
| **Warm Prefix Cache TTFT** (`bs=1`: `32K` [`36,604` tot / `36,352` cached, `252`-tok tail] / `8K` [`9,154` tot / `8,704` cached, `450`-tok tail]) | `317.8 ms` / `329.4 ms` | **`277.8 ms` / `320.0 ms`** | **`−40.0 ms` (`−12.6%`)** / **`−9.4 ms` (`−2.9%`)** |
| **Long-Context Decode** (`9` cells: `1K / 32K / 128K` × `bs=1/2/4`, `T=0.7`, `thinking=off`, `max_tokens=256`, agg `tok/s`) | `1K`: `73.9 / 90.8 / 112.3`<br>`32K`: `70.3 / 92.7 / 111.5`<br>`128K`: `63.6 / 86.1 / 108.0` | **`1K`: `74.4 / 91.6 / 110.5`**<br>**`32K`: `73.8 / 95.3 / 115.3`**<br>**`128K`: `65.1 / 88.8 / 111.1`** | **`+2.15%` mean / `+2.71%` med** (`8/9` pos; `32K +2.71%..+5.07%`, `128K +2.38%..+3.10%`) |
| **Looped-Depth Decode** (`8` cells: `40L / 52L / 64L / @auto` [adaptive `40L↔52L` recurrence via `sushi-dsv41-loop-v1`] × `bs=1/4`, `T=0.0`, `thinking=on`, `max_tokens=320`, agg `tok/s`) | `40L`: `82.8 / 138.8` · `52L`: `66.0 / 105.1`<br>`64L`: `53.0 / 80.6` · `@auto`: `68.5 / 111.9` | **`40L`: `83.1 / 138.3` · `52L`: `66.8 / 106.2`**<br>**`64L`: `55.2 / 82.5` · `@auto`: `69.7 / 114.9`** | **`+1.63%` mean / `+1.42%` med** (`7/8` pos; `64L +4.13%/+2.30%`, `@auto +1.74%/+2.67%`) |
| **Short-Context Decode** (`14` cells, `<1K`, `T=0/0.7/1.0`, `thinking=off`, `max_tokens=300–400`, agg) & **Copy-Edit Prediction** (`4` cells, `T=0.0`, `thinking=off`, `max_tokens=900`, agg) | `code T=0.7 bs=4`: `148.1`<br>`without pred bs=4`: `184.1 tok/s` | **`code T=0.7 bs=4`: `149.9`**<br>**`without pred bs=4`: `188.3 tok/s`** | Short decode **`+0.21%` mean** (`9/14` pos); copy-edit **`+0.70%` mean** (`3/4` pos; `with pred bs=1` `187.5 → 188.4`) |
| **Contended `bs=4` Interleave ITL** (`16K` / `32K` cold joiner, `< 500 ms`) | `394.8 / 388.9 ms` worst max | **`397.4 / 399.2 ms` worst max** | **PASS** (`>100 ms` below `500 ms` SLA) |
| **NVMe Spill v2 (legacy POSIX end-to-end HTTP TTFT, `18.3K` tok: cold seed → RAM → cold disk restore + tail prefill)** | `5,455 → 326 → 1,093 ms` | **`5,383 → 306 → 1,113 ms`** | Seed `−72 ms`, RAM `−20 ms`, Disk `+20 ms` (`+1.8%`, `4.84×` vs cold prefill, `17,920` tok restored; see Section 1 for `rc2.6` chunk-slab + AIO backend) |
| **Idle / Worst-Case Stress `MemAvailable`** (Rank 0 / Rank 1; `5.0 GiB` safety floor) | `17.91 / 18.71 GiB` idle<br>`11.74 / 12.49 GiB` peak | **`18.03 / 17.06 GiB` idle**<br>**`11.51 / 11.00 GiB` peak** | **PASS** (**`2.2×` the `5.0 GiB` floor, `+6.0 GiB` headroom**; `13/13` online + `4/4` spill + `4/4` `T=0` SHA-256 bit-exact) |

### 1b. Carried-Forward `v1214-spark-rc2.4` Memory Reclaim & Agentic/I/O Hardening (Unchanged Frozen Weights)

| Capability / Measurement (`v1214-spark-rc2.4`) | `rc2.3` / OFF Baseline | **`v1214-spark-rc2.4` Verified** | Scope / Notes |
|---|---:|---:|---|
| Clean idle `MemAvailable` (Rank 0 / Rank 1) | `16.32 / 17.15 GiB` *(same-bin OFF)* | **`17.95 / 18.77 GiB`** | **`+1.63 / +1.62 GiB`** (`+3.25 GiB` cluster); `/dev/zero` NCCL shmem `1,353.4 → 234.0 MiB`/Spark |
| Post-stress `MemAvailable` (multi-workload suite incl. `4× 36.2K` + `128K` prefill) | `11.87 / 13.22 GiB` *(`rc2.3`)* | **`14.39 / 15.09 GiB`** | **`+2.52 / +1.87 GiB`** (`+4.39 GiB` cluster); `100%` `T = 0` SHA-256 parity & `8/8` `bs=1 == bs=4` invariance |
| Peak `128K` cold-prefill `MemAvailable` (`cached_tokens=0`) | `16.18 / 16.86 GiB` | **`17.80 / 18.46 GiB`** | **`+1.62 / +1.60 GiB`** headroom; same-binary cold prefill delta `−0.07%` (`8K`) to `−0.64%` (`32K`), `−0.36%` (`128K`) |
| Contended `bs=4` prefill interleave ITL (`16K` / `32K` cold joiner, `< 500 ms`) | `399.1 / 391.6 ms` | **`390.2 / 385.4 ms`** | Median max ITL (`chunk=1024 tok / 50 ms` slice); `4/4` exact needle recall on `4× 36.2K` (`~145K` active KV) |
| `tool_choice="none"` KV prefix reuse (`TF_SERVER_KEEP_NONE_TOOLS=1`) | `0` cached / `5` tok | **`1,536` cached (sync & SSE)** / **`291` tok (`== auto`)** | `0` tool calls emitted; fixes OpenAI & Anthropic `/v1/messages/count_tokens` prefix-cache bust |
| Nested DSML tool-call parser (`TF_SERVER_DSML_NESTED=1`) | `91/144` (truncated) | **`144/144` spaced & `150/150` unspaced exact** | Balanced depth tracking (`<｜DSML｜tool_calls>` & `<｜DSML｜function_calls>`), 100% sync == SSE parity |
| Pre-image text snapshot on image swap (`TF_DS_PREIMAGE_MARK=1`, `2,461`-tok prompt) | `0` cached | **`1,024` cached tokens** | `red → blue` image swap reuses pre-image text prefix with `0` cross-image KV leakage |
| Engram Linux AIO deadline (`TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000`) | Unbounded wait | **30s monotonic deadline + `-EAGAIN` reap-retry** | Use-after-free-safe slot abandonment on NVMe stall; `6/6` fault tests pass; `0%` steady-state overhead |

### 1c. Carried-Forward `v1214-spark-rc2.3` Direct `read1(4096)` Micro-Benchmarks (`T = 0` Greedy)

Measured with `TF_DS_TREE_SPEC=1` + `TF_DS_TREE_TEMP_ONLY=1` (greedy linear MTP drafting; opt-in `LiteTree-DSpark` is inactive at `T = 0`, explaining higher decode throughput than Table 2's stochastic `T = 0.7` `512`-token prose/code sweeps):

| Capability / Measurement (`v1214-spark-rc2.3`, `T = 0` greedy) | Verified Live Result | Scope / Notes |
|---|---:|---|
| Steady-state decode (`bs=1`, `8.5K` structured ledger prompt, `1,400`-tok gen, `reasoning_effort="low"`, `n=3` med) | **`115.4 tok/s`** (`40L` `D=1`) / **`88.0 tok/s`** (`52L` `D=2`) | Direct `read1(4096)` SSE streaming (`115.38` / `87.98 tok/s`) |
| `4× 290.6K`-token concurrent streams (`max_tokens=131,072` each, `reasoning_effort="none"`) | **`99.90%` cache reuse (`290,304` tok), `0` drops** | `4/4` HTTP `200`, `0.81–2.46 s` Turn-2 warm-cache TTFT; `TF_DS_SLAB_INIT_HEADROOM=16384` cuts `bs=4` idle output-headroom lockup **8×** (`33.33% → 4.17%`) with bit-exact mid-decode grow (`16K → 16.9K`) and overlapping `DtoD` shift |
| Adaptive `@auto` depth (`TF_DS_LOOP_AUTO_ONLY=1`, `TF_DS_LOOP_THINK_ONLY=1`, `TF_DS_LOOP_MIN_THINK_TOKENS=128`, `bs=1`, `n=1` spot checks) | **`109.7 tok/s`** routine (**`+29.2%`**) / **`103.3 tok/s`** visible code (**`+28.7%`**) | Routine Python (`91`-tok prompt, `55` think + `457` code, `effort="low"`) stays `40L` (`109.72 tok/s`) vs `always-52L auto` (`84.89 tok/s` with `TF_DS_LOOP_THINK_ONLY=0`, `TF_DS_LOOP_MIN_THINK_TOKENS=0`). Deep coding (`214`-tok prompt, `1,088` think + `512` visible code, `effort="high"`) escalates to `52L` at think token `128` (`74.71 tok/s` in `<think>`) and downshifts to `40L` on `</think>` (`103.32 tok/s` visible vs `always-52L auto` `80.29` visible / `79.35` overall and explicit `52L` `80.20` visible / `79.38` overall; overall `@auto` is `82.30 tok/s`, `+3.7%`, with one `~76 ms` `</think>` burst overlap). `TF_DS_LOOP_AUTO_ONLY=1` keeps explicit `D=2`/`D=3` untouched |
| Mixed-depth `bs=4` parity — Run A (non-escalating) & Run B (token-`128` escalation) | **Run A: `4/4` bit-exact (`TF_DS_TREE_SPEC=1` + `TF_DS_DECODE_CACHE_COMMIT=1`); Run B: `4/4` bit-exact (speculative drafting off, `draft=false`)** | Run A: concurrent `40L + 52L + @auto` (routine) `+ @auto` (`effort="none"`). Run B: concurrent `40L + 52L + @auto` (`effort="high"` escalation) `+ @auto` (`effort="none"`) (with speculative drafting on [`draft=true`], batch-dependent speculative window width shifts the round crossing token `128` by `1–4` tok, which can cause benign trajectory divergence while keeping pure `40L`/`52L` prefix caches 100% isolated); follow-up `52L` probe after hybrid `5,610`-tok prompt + `768`-tok think `@auto` reuses `5,120` prompt-only tokens (`0` decode-checkpoint leakage) |
| Contended `bs=4` prefill interleave (`1024 / 50 ms`, `3× 240`-tok `40L` decodes + `12,227`-tok prefill, `n=2`, `666` intervals) | **Worst overlap `p95` `386.7 ms` · Abs max `422.5 ms` (`0/666 >= 500 ms`)** | Prefill mean `2,583.1 tok/s`; worst-stream full `p95 = 363.2 ms`, worst-stream overlap `p95 = 386.7 ms`, abs-max headroom `77.5 ms` below `500 ms`. Fallback: drop to `512 / 100 ms` if heavy `bs=4` `D=2`/`D=3` or `>12.2K` prefills breach `500 ms` |
| Multi-turn Vision + KV Prefix Warm Replay (`17× 1080p` frames, `TF_DS_VISION_PREP_CACHE=1`, `256 MiB` LRU, `n=3` med) | **`22.5 s` → `3.20 s` → `1.49 s`** *(end-to-end turn wall-clock med)* | Combines KV prefix reuse (`15,360` / `16,384` cached tokens) + Rank 0 ViT patch-prep LRU (no isolated `TF_DS_VISION_PREP_CACHE=0` control in this row): Turn 1 cold (`15.5K` tok) → Turn 2 (`15.4K` hit) → Turn 3 (`16.4K` hit) |

### 2. Core Prefill, Decode & Reasoning Baselines (Same Frozen Weights)

| Metric | Verified Result | Engine / Scope Notes |
|---|---:|---|
| Cold prefill (`46.5K` / `131K` synthetic NIAH; `v1214-spark-rc2.1` pre-`NCCL_TRIM`) | **`3,603.5`** / **`3,841.9 tok/s`** | `1.70×` faster than `EXL3 2.9 bpw` (`2,119.9 tok/s` at `46.5K` on `2× DGX Spark`); `1/1` needle pass (synthetic `131K` NIAH vs Table 1a's `142.9K` natural corpus) |
| `512`-tok `T = 0.7` decode (`<1K` prompt, `v1214-spark-rc2.1` + opt-in `LiteTree-DSpark`) | **`96.1`** (`bs=1`) / **`156.1`** (`bs=4` agg, `39.0`/stream) **`tok/s`** | Code, thinking OFF (`62.4` `bs=1` / `114.9` `bs=4` agg [`28.7`/stream] on thinking-ON prose; `bs=1` `47.7` at `52L` `D=2`, `38.7` at `64L` `D=3`) |
| `AIME 2025 I & II (#11–#15)` (`bs=4`, `effort="high"`, `T=0.7`) | **`10/10` (`100%`)** at `D=1` (`40L`) & `D=3` (`64L`) | `141.83 agg tok/s` (`35.5`/stream, `D=1`, `516.2 s`) / `86.84 agg tok/s` (`21.7`/stream, `D=3`, `863.8 s`), `100%` natural `stop` (`v1214-spark-rc2.1` + `LiteTree`) |
| `GPQA Diamond` (24-Q slice, `bs=4`, `effort="high"`, `T=0.7`) | **`22/24` (`91.7%`)** at `D=1` (`40L`) & `D=2` (`52L`) | `610.1 s` (`D=1`, `131.55 agg tok/s`, `32.9`/stream) / `769.9 s` (`D=2`, `100.30 agg tok/s`, `25.1`/stream), `24/24` natural `stop` |
| `AIME 2025 I` effort scaling (`low` / `high` / `max`, `40L`, `bs=4`, `T=0.7`, `v1214-spark-rc2.1` + `LiteTree`) | **`15/15`** / **`14/15`** / **`15/15`** | Monotonic `<think>` scaling: `2,937 → 4,314 → 4,775` mean thinking tokens |
| Ground-truth NLL / PPL (50-prompt curated [`40` multi-domain + `10` high-entropy] / 40-prompt multi-domain subset) | **`1.39079` (`PPL 4.0180`)** / **`0.75944` (`PPL 2.1371`)** | `−2.06%` / `−2.29%` PPL vs pre-E-Means uniform 4-bit `W_down` (`0.033615` mean KL vs local `EXL3 2.9 bpw`; `15/15` [`100%`] argmax next-token agreement vs local `EXL3 2.9 bpw` across `8K–64K` prompts; dense upstream FP8 [`~703 GiB` incl. Engram] exceeds `256 GiB` cluster UMA and cannot be benchmarked locally) |

### 3. Historical Pre-E-Means Smoke Checks (Prior Uniform 4-Bit `W_down` Weights)

Measured on the earlier pre-E-Means uniform 4-bit `W_down` revision (identical 37-layer bit allocation before the `−2.29%` PPL Meta FAIR E-Means upgrade):

| Suite | Split / Config | Verified Result |
|---|---|---:|
| `IFEval` smoke slice | `n=20`, `thinking=off` | **`19/20`** (`95.0%`) |
| `ChartQA` smoke slice | `n=20`, lossless PNG vision | **`17/20`** (`85.0%`) |
| `BFCL v3` tool calling | `n=200`, `thinking=on` | **`172/200`** (`86.0%`, `200/200` valid tool calls) |
| `RULER` `64K + 128K` long-context | `n=24`, `thinking=on` | **`24/24`** (`100.0%`) |

---

## Verified `v1214-spark-rc2.9` Runtime Toggle Block

`v1214-spark-rc2.9` adds 3 default-OFF server/host hardening toggles (`TF_SERVER_DSML_HOLD_MAX_BYTES=131072`, `TF_SERVER_SSE_DATA_KEEPALIVE_S=15`, `TF_DS_REP_GUARD=1`, enabled by default in the companion recipe with zero CUDA/kernel edits; set to `0` for exact `rc2.8` behavior), carrying forward `v1214-spark-rc2.8`'s 3 default-OFF compute toggles (`TF_DS_TFQ3_FP8_GU_OPT=1`, `TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`, enabled by default in the companion recipe for 80-register Direct-FP8 MoE gate/up decode and `2.16×–2.65×` `bs=1` / `1.43×–1.83×` `bs=4` grammar-aware MTP speculation; always keep `TF_DS_TFQ3_FP8_GU_OPT` identical on both ranks). `v1214-spark-rc2.7` constrained decoding (`response_format`, `guided_regex`, `guided_choice`, `allowed_token_ids`, `logit_bias`, and TensorFold's `soareverix` weighted-choice prior object) and OpenAI `logprobs` remain native per-request API fields requiring **no environment toggle** (`0` unconstrained overhead), while the optional `WSPP0001`/`WSPT0001` weight-patch/trace hooks stay OFF unless explicitly set. All 3 `v1214-spark-rc2.9` flags, 3 `v1214-spark-rc2.8` flags, 3 `v1214-spark-rc2.6` chunk-slab spill flags, 18 `rc2.5` flags, and 4 `rc2.4` TensorFold engine flags default to OFF in the compiled binary (bit-exact fallback when unset/`0`; `NCCL_*` and `MALLOC_*` are library/glibc env vars — unset them for legacy behavior). All recommended serving toggles are pre-configured by the companion recipe (`engine/env.direct-fp8-1214.example`, `scripts/config.env.example`, and `./scripts/spark-setup`); reference Podman/Docker `-e` flags:

```text
# Reference container -e flags for 2x DGX Spark (128.00 GiB UMA/node; set in engine/env.direct-fp8-1214.example)
# --- v1214-spark-rc2.9 DSML streaming hold-cap, route-safe OpenAI SSE keepalive & repetition guard (3 toggles + 2 tuning params) ---
-e TF_SERVER_DSML_HOLD_MAX_BYTES=131072 # Rank 0: fail-open cap for unclosed/malformed <｜DSML｜ blocks (0=legacy indefinite hold)
-e TF_SERVER_SSE_DATA_KEEPALIVE_S=15    # Rank 0: valid empty-delta chat.completion.chunk heartbeats on /v1/chat/completions (0=legacy : ping)
-e TF_DS_REP_GUARD=1                    # Rank 0: zero-alloc token-cycle repetition breaker (p=1..64, auto-bypassed on grammar constraints & logit controls; 0=off)
-e TF_DS_REP_GUARD_MIN_TOKENS=192       # minimum cycle-token floor for p>=2 (wired in recipe when TF_DS_REP_GUARD=1; >= 2)
-e TF_DS_REP_GUARD_MIN_REPS=8           # minimum consecutive cycle repeats (wired in recipe when TF_DS_REP_GUARD=1; >= 2)
# --- Carried-forward v1214-spark-rc2.8 80-reg Direct-FP8 MoE gate/up & grammar-aware MTP speculative decoding (3 flags) ---
-e TF_DS_TFQ3_FP8_GU_OPT=1             # 80-reg (50% GB10 occ, 0 spills) Direct-FP8 MoE gate/up decode kernels (MUST match on Rank 0 & Rank 1)
-e TF_DS_GRAMMAR_SPEC=1                # grammar-aware MTP speculative decoding (Rank 0; 2.16x-2.65x bs=1 / 1.43x-1.83x bs=4, 100% bit-exact)
-e TF_DS_GRAMMAR_SPEC_PRUNE=1          # draft-head invalid-token pruning (Rank 0; +4.17% on tight regex bs=1; set 0 as kill-switch retaining 99.3% gain)
# --- Carried-forward v1214-spark-rc2.7 native constrained decoding & OpenAI logprobs (always ready per-request; optional engine-level WSP ABI default OFF) ---
# -e TF_DS_WSP_PATCH=/patches/my_patch.wsp   # optional engine-level WSPP0001 weight patch (pass via config.env TF_* override; manual container bind-mount needed if outside /model)
# -e TF_DS_WSP_DUMP=/traces/wsp_trace.bin    # optional engine-level WSPT0001 Rank 0 tracer (pass via config.env TF_* override; manual writable container bind-mount needed)
# --- Carried-forward v1214-spark-rc2.6 DeepSeek 3FS-inspired chunk-slab NVMe KV spill backend (3 flags) ---
-e TF_DS_SPILL_CHUNK_ENGINE=1          # lazily grown fixed-stride chunk slabs + ARM64 hardware CRC32X WAL/ckpt + atomic extent pinning (0=legacy POSIX)
-e TF_DS_SPILL_CHUNK_AIO=1             # persistent raw Linux kernel AIO (Podman default-seccomp compatible, 0=sync pread)
-e TF_DS_SPILL_CHUNK_COMPACT=1         # idle background group compaction for fragmented multi-day retention
# --- Carried-forward v1214-spark-rc2.5 Blackwell sm_121, algorithmic & 2-GPU Vision DP2 speedups (18 flags) ---
-e TF_DS_TOPK_RADIX_V2=1               # 1-2 pass warp-aggregated radix top-k (n >= 4096) + Programmatic Dependent Launch (PDL)
-e TF_DS_TOPK_FUSED_GATHER=1           # fused tile-gather + top-k + sort
-e TF_DS_INDEX_SCORE_U32=1             # 4-byte u32 streaming .EF prefill index scores
-e TF_DS_L2_PERSIST=1                  # strict 4 MiB GB10 persisting L2 window pinning decode scratch
-e TF_DS_TREE_PDL=1                    # Blackwell Programmatic Dependent Launch across tree planning kernels
-e TF_DS_LOOP_PDL=1                    # Blackwell Programmatic Dependent Launch across recurrent loop kernels
-e TF_DS_PROMPT_CACHE_TRIE=1           # block-hashed prefix index + O(1) dual-LRU in prompt cache
-e TF_DS_SPILL_TRIE=1                  # block-chain prefix trie + O(N log N) conversation-bucketed spill eviction
-e TF_DS_SLAB_FAST_PLACE=1             # O(K) sorted-interval KV-slab placement
-e TF_DS_TOK_FAST=1                    # open-addressed BPE word cache + [256]u32 LUT + SIMD JSON + zero-alloc SSE
-e TF_DS_VISION_FAST=1                 # 8-bit PNG + ARM CRC32X + MT NEON/SVE2 bicubic image prep
-e TF_DS_SUFFIX_FLAT=1                 # flat intrusive SuffixLookup + O(1) graph-cache LRU
-e TF_DS_DENSE_V4=1                    # sm_121 dense3_v4 small-window banded decode (uses dsv41_dense3_v4.fatbin)
-e TF_DS_SPARSE_MLA_EF=1               # STG.E.EF write-only out + q .EF + ordered REDUX in sparse MLA prefill
-e TF_DS_VISION_PAR_PREP=1             # parallel multi-image host preparation
-e TF_DS_VISION_ASYNC=1                # pinned zero-sync ViT patch uploads
-e TF_DS_VISION_DP2=1                  # 2-GPU Data-Parallel ViT across both Sparks (17x 1080p: 23.5s -> 14.3s; needs /model/model-vision.safetensors on both ranks)
-e TF_DS_ENGRAM_ASYNC_COMM=1           # async GPU Engram prefill communication
# --- Carried-forward v1214-spark-rc2.4 UMA reclaim (unset for legacy) & agentic/AIO hardening (0=legacy) ---
-e NCCL_MAX_NCHANNELS=4                # recipe ENGINE_NCCL_TRIM=1: trims /dev/zero NCCL shmem 1,353 -> 234-244 MiB/Spark (+3.25 GiB cluster idle combined w/ MALLOC_TUNING)
-e NCCL_BUFFSIZE=2097152
-e NCCL_PROTO=Simple
-e MALLOC_ARENA_MAX=2                  # recipe ENGINE_MALLOC_TUNING=1: caps glibc arenas/heap under sustained load (+4.39 GiB cluster post-stress)
-e MALLOC_MMAP_THRESHOLD_=131072
-e MALLOC_TRIM_THRESHOLD_=131072
-e TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000   # 30s monotonic Engram Linux AIO deadline + -EAGAIN reap-retry (0=legacy)
-e TF_SERVER_KEEP_NONE_TOOLS=1         # keeps prompt tool schema on tool_choice="none" (KV cache hit, 0 tool calls emitted)
-e TF_SERVER_DSML_NESTED=1             # balanced nested DSML + <｜DSML｜function_calls> parser (sync & SSE exact)
-e TF_DS_PREIMAGE_MARK=1               # grid-aligned pre-image text snapshot mark for zero-leakage image-swap KV reuse
# --- Core 1M context, 1.5M KV pool, vision, speculative drafting, prefix cache & NVMe Spill v2 ---
-e TF_DS_VISION=1                      # enables 32-layer ViT sidecar (required for multimodal & TF_DS_VISION_DP2=1)
-e TF_DS_TREE_SPEC=1                   # enables Marginal Value Theory (MVT) speculative tree drafting & verification
-e TF_DS_TREE_TEMP_ONLY=1              # applies tree branching at T > 0 while preserving exact linear MTP at T = 0
-e TF_DS_R66_HEDGE=1                   # enables Keyed Gumbel Hedge (distribution-exact counter-keyed Gumbel tree drafting; R66 is the frozen compiled flag prefix)
-e TF_DS_R66_HEDGE_W=0.50              # Keyed Gumbel Hedge mixing weight
-e TF_DS_MARKOV_Q8=1                   # enables INT8 Markov head (per-row symmetric INT8 Tensor-Core MTP draft scorer, 16.06 MiB/rank)
# -e TF_DS_R66_LITETREE_PATH=/litetree/litetree_dspark_v1.bin  # optional 457.7 KiB BF16 tree rescorer (opt-in via LITETREE_PATH in scripts/config.env)
# -e TF_DS_LOOP_DIR=/loop-adapter                              # optional native 1214 3-depth loop adapter (opt-in via `spark-setup start --experimental-looping`)
-e TF_DS_POOL=1572864                  # 1.5x native 1M context MLA KV pool (1,572,864 tokens; 1,335 MiB/rank)
-e TF_DS_PROMPT_CACHE_GIB=4            # 18.03 / 17.06 GiB (R0/R1) clean idle UMA w/ DP2 Vision (11.51 / 11.00 GiB in rc2.5 17-suite stress; 10.21 / 10.13 GiB post-soak after rc2.9 4-agent soak)
-e TF_DS_DECODE_CACHE_COMMIT=1         # checkpoint accepted decode prefixes at 512-tok grid crossings (auto-skipped on hybrid @auto)
-e TF_DS_PROMPT_CACHE_GRID=512         # 512-tok cache & NVMe spill grid (compiled-in default: 2048)
-e TF_DS_VISION_PREP_CACHE=1           # Rank 0 SHA-256 LRU for prepared ViT image patches
-e TF_DS_VISION_PREP_CACHE_MIB=256     # holds up to 24 max-patch 1080p frames (raise to 512 for 25-49 frames)
-e TF_DS_PREFILL_INTERLEAVE_CHUNK=1024 # proven <500 ms ITL (397/399 ms worst max @ 16K/32K); drop to 512/100 if D=2/D=3 breaches 500 ms
-e TF_DS_PREFILL_INTERLEAVE_MS=50
-e TF_DS_SLAB_INIT_HEADROOM=16384      # caps initial KV reserve to len+16K (4.17% lockup at bs=4) + on-demand grow/relocate (0=legacy)
-e TF_DS_LOOP_AUTO_ONLY=1              # scopes THINK_ONLY & MIN_THINK_TOKENS strictly to loop_mode="auto" (explicit D=2/D=3 invariant)
-e TF_DS_LOOP_THINK_ONLY=1             # downshifts @auto to fast 40L on visible output after </think>
-e TF_DS_LOOP_MIN_THINK_TOKENS=128     # keeps @auto at 40L for tokens 0..127 of <think>; escalates to 52L at token index 128
-e TF_DS_SPILL_GIB=128                 # physical spill cap (config.env NVME_SPILL_GIB="128" 1 TB-safe default; set "512" on 4 TB Sparks ONLY with CHUNK_ENGINE=1, wiring --spill-gib 512 + TF_DS_SPILL_GIB=512; pair with SPILL_MIN_FREE_GIB="100" / `spark-setup start --spill-min-free-gib 100`; set NVME_SPILL_GIB="0" in config.env to cleanly disable all spill mounts & env vars)
# -e TF_DS_SPILL_MIN_FREE_GIB=100      # wired automatically when SPILL_MIN_FREE_GIB="100" in config.env or `spark-setup start --spill-min-free-gib 100` is set (unset uses compiled 50 GiB floor)
-e TF_DS_SPILL_MIN_TOKENS=4096         # symmetric on BOTH Rank 0 and Rank 1 (+ CLI --spill-min-tokens 4096; env takes precedence on leader gate)
```

---

## Quick Verification & Usage

All `sh` code blocks below are comment-free and run verbatim in interactive `bash`, `zsh`, and `fish`. The companion repo ships a strictly non-sensitive certified environment & release manifest (`manifests/certified-v1214-spark-rc2.9.json`: `Ubuntu 24.04.5 LTS` / `DGX OS 7.6.0`, kernel `7.0.0-1025-nvidia`, NVIDIA driver `580.178.04` [min `>= 580`], CUDA `13.0` [min `>= 12.8` for `sm_121`], rootless Podman `4.9.3` [CDI `<= 0.6.0` on Podman `4.9.x`] or Docker `29.6.2`, dual-rail 200 GbE RoCEv2 `MTU 4200` [min `>= 4096`] `GID 3`, headless `multi-user.target`, `2200 MHz` GPU clock cap, Python `3.12.3` [min `>= 3.10`]) checked automatically by `spark-setup doctor` (separating hard blockers from non-blocking baseline drift) and `spark-setup plan`.

Ensure the base model directory (`/srv/models` by default) exists and is writable by your user on **both** Sparks (e.g., `sudo mkdir -p /srv/models` and `sudo chown` to your user), or choose a user-writable `--model-root` during `wizard`.

1. **Clone the companion recipe on Head Spark (Rank 0), run read-only `doctor` (replace `user@198.51.100.11` with Worker Spark's SSH target; RFC 5737 example IP shown), configure via `wizard`, and inspect `plan`:**
   ```sh
   git clone https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git
   cd DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks
   ./scripts/spark-setup doctor --worker user@198.51.100.11
   ./scripts/spark-setup wizard
   ./scripts/spark-setup plan
   ```
2. **Stage and verify both the `338`-file weight pack (`SHA256SUMS.txt` `336/336`; requires `huggingface_hub >= 0.34`) AND the `189.12 GiB` official Engram shards (`47–48`) on Head and Worker (turnkey `fetch` — preview first with `--dry-run`):**
   ```sh
   ./scripts/spark-setup fetch --dry-run --sync-worker
   ./scripts/spark-setup fetch --sync-worker
   ```
   *(Manual alternative without `fetch`: run `./scripts/spark-setup download-plan` to print the exact `hf download`, `SHA256SUMS.txt` `336/336` verification, Head symlink wiring, Worker `mkdir`, `rsync -aHL`, and `--checksum` verification commands for `tfpw/*rank1*.fp8.tffpw`, `rank-cache/rank1of2-*.bin`, shared `dense-overlay/`, `tables/`, `kit/`, optional `adapters/`, and the external Engram shards. Both top-level `SHA256SUMS.txt` [`336/336` hashed payload files, excl. `manifest.json` & `SHA256SUMS.txt`] and `kit/tools/verify_kit.sh` [`223/223` hashed kit payload files] verify cleanly.)*
3. **Build the `v1214-spark-rc2.9` container image on Head Spark (automatically streaming the identical tag to Worker over SSH; supports `--local-only`, `--push-only`, and `--dry-run`), launch, and verify status (Podman default, Docker optional):**
   ```sh
   ./scripts/spark-setup build-engine
   ./scripts/spark-setup start
   ./scripts/spark-setup status
   ```
   Once healthy, `GET http://127.0.0.1:8888/health` returns `{"status":"ok"}` without authentication, while OpenAI endpoints under `http://127.0.0.1:8888/v1` require `Authorization: Bearer <KEY>` using the auto-generated `0600` key in `$HOME/.local/state/dsv41-1214/api-key` (see the companion repo `README.md` for copy-paste `curl` smoke tests).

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
- **Engine & Research Acknowledgments:** Built for **TensorFold** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) by **Ash Hart**, extended with [`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold)'s `deepseek-v41-zig` TP2 port by **Bertholomus AI** and our [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold) Direct-FP8 fork), inspired by **Antirez / DwarfStar**'s vertical single-model optimization philosophy, using **ExLlamaV3 (turboderp)** on the `~9.2 GiB/rank` active dense/head/`L20–L22` subset, **QuIP# / QTIP** Hadamard + LDLQ + trellis quantization principles, **Meta FAIR E-Means** 4-bit centroid quantization, **SoloSpec (NVLabs)** insights, and **DeepSeek 3FS** chunk-engine / direct-AIO primitives inspiring the `rc2.6` chunk-slab KV spill backend.

---

## Limitations & Safety Notes

- Requires **2× NVIDIA DGX Spark (GB10, `sm_121`, `128 GiB` UMA each)** connected over Dual-Rail 200 GbE RoCEv2 (single-rail 200 GbE works but was not separately benchmarked). Single-node deployment is not supported for TP2 shards.
- Pair these weights with [`Gdetrane/TensorFold`](https://github.com/Gdetrane/TensorFold/releases/tag/v1214-spark-rc2.9) tag **`v1214-spark-rc2.9`** and the bundled `tables/pw_fp8_tables.bin` (`0a51fc71…`); mismatched lookup tables (or mismatched `TF_DS_TFQ3_FP8_GU_OPT` across Rank 0 and Rank 1) fail digest validation (`Tfq3Mismatch`).
- Do **not** load loop adapters trained on earlier DeepSeek-V4.1 checkpoint revisions (such as `1017`) onto `1214` weights — use only the bundled `adapters/sushi-dsv41-loop-v1/`.
- Upgrading the engine tag changes the NVMe Spill v2 compatibility digest and starts a clean per-rank spill directory; restart Rank 0 and Rank 1 together.
- Quantized weights inherit the capabilities, biases, and safety profile of `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
