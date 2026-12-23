# Parameter Tuning & Tradeoff Guide (`2× DGX Spark GB10`)

Practical engineering guide to every major runtime knob, memory budget tradeoff, `v1214-spark-rc2.9` DSML streaming hold-cap / OpenAI SSE keepalive / opt-in token-cycle repetition circuit breaker, `rc2.8` grammar-aware MTP speculative decoding & 80-register Direct-FP8 MoE gate/up kernels, `rc2.7` native full-vocabulary constrained decoding & OpenAI `logprobs`, `rc2.6` 3FS-inspired chunk-slab NVMe KV spill engine, `rc2.5` Blackwell `sm_121` / algorithmic / 2-GPU Vision DP2 optimizations, `rc2.4` UMA memory reclaim & agentic/AIO hardening, KV-slab and caching controls, thinking-effort scaling, and adaptive looping depth for serving `DeepSeek-V4.1-Flash-1214` (**552B MoE**, `40` base layers `L00–L39`, where `37L` = 37 Direct-FP8 MoE layers `L00–L19, L23–L39` and `L20–L22` stay in `EXL3`; `40L / 52L / 64L` = loop depths `D = 1 / 2 / 3`) on **two NVIDIA DGX Spark (`128.00 GiB` UMA each, `256 GiB` cluster total)**.

> **Direct-FP8 (`-FP8`) naming & quantization disclosure:** The HuggingFace pack [`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`](https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8) executes **Direct-FP8 (`E4M3`) Tensor Core compute** directly from custom quantized codebooks — **not** dense 8-bit FP8 weight storage. Resident GPU weights (`~84.5 GiB`/Spark, `~2.63 bpw` effective overall across `552B` resident parameters) pair **37 MoE layers in `2.56 bpw TFQ3` (TensorFold 3-bit-class codebook) TensorFold Packed Weights (`TFPW`)** (`75.29 GiB`/rank) with **`EXL3` dense/attention/head + `L20–L22` layers** (`~9.2 GiB`/rank active GPU memory loaded from `12.98 GiB`/rank pre-built `rank-cache/` files), excluding the **`189.1 GiB`/node** NVMe-streamed official Engram N-gram tables.

All defaults match `./scripts/spark-setup wizard`, `scripts/config.env.example`, and `engine/env.direct-fp8-1214.example`. Every quantitative number below is taken verbatim from live `2× DGX Spark` measurements at `2200 MHz` GPU clock caps over Dual-Rail 200 GbE RoCEv2 (`read1(4096)` = unbuffered single-syscall SSE streaming read; `MVT` = Marginal Value Theory speculative tree budgeting).

---

## 1. Verified `v1214-spark-rc2.9` Production Defaults

| Parameter | Default | Env / CLI Flag | Why This Default |
|---|---:|---|---|
| DSML streaming hold-cap, OpenAI SSE keepalive & repetition guard (`rc2.9`) | **All 3 ON in recipe** (default OFF in binary) | `TF_SERVER_DSML_HOLD_MAX_BYTES=131072`, `TF_SERVER_SSE_DATA_KEEPALIVE_S=15`, `TF_DS_REP_GUARD=1` (optional tuning: `TF_DS_REP_GUARD_MIN_TOKENS=192`, `TF_DS_REP_GUARD_MIN_REPS=8`) | Closes indefinite silent streaming stalls when an unclosed or malformed `<｜DSML｜` block buffers forever (strict `> N` UTF-8-safe single-block fail-open with clean recovery on subsequent valid blocks), sends valid empty-delta `chat.completion.chunk` SSE heartbeats every `15 s` on `/v1/chat/completions` so strict OpenAI/agent-harness stream clients never hit idle timeouts during long prefills or holds (while keeping `/v1/completions`, `/v1/responses`, and `/v1/messages` cleanly isolated), and breaks degenerate unconstrained token-cycle loops (`p ∈ [1..64]`) in `< 5 s` (`192` tok, `finish_reason="length"`) with zero allocations, mandatory bypass on constrained/grammar requests (`0` trips on `50/50` `json_schema_50` and `[0]*120` JSON), and `0` false positives across `1,463,456` archived real tokens (`0` GPU/kernel edits; set all 3 to `0` for bit-exact `rc2.8`). |
| Grammar-aware MTP & 80-reg MoE (`rc2.8`) | **All 3 ON in recipe** (default OFF in binary) | `TF_DS_TFQ3_FP8_GU_OPT=1`, `TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1` | `GU_OPT=1` trims Direct-FP8 MoE gate/up registers `128 → 80` (`33.3% → 50.0%` GB10 SM occupancy, `0` spills; `18/18` paired wins vs `GU_OPT=0`, one-sided exact sign test `p = 3.8×10^-6`, `+0.68%` `M=1` / `+1.23%` `bs=4`, kernel duration `−2.85%` to `−6.23%`/call; must match identically on both ranks). `GRAMMAR_SPEC=1` replaces `rc2.7`'s single-token fallback on constrained streams with true multi-token MTP speculation (combined `rc2.8` delivers `2.16×–2.65×` `bs=1` / `1.43×–1.83×` `bs=4`, `50/50` adversarial JSON valid & bit-exact in `37.7 s` vs `68.5 s` [`1.82×`]; `PRUNE=0` is a clean kill-switch retaining `99.3%` of composite speedup while `PRUNE=1` adds `+4.17%` on tight `guided_regex bs=1`). |
| Constrained decoding & OpenAI `logprobs` (`rc2.7`) | **Always ready (per-request opt-in, `0` unconstrained overhead)** | Request fields: `response_format` (`json_object`, `json_schema`), `guided_regex`, `guided_choice`, `allowed_token_ids`, `logit_bias`, `logprobs`, `top_logprobs` (`1..20`) | Full-vocabulary (`129,280`-token) native `LogitsProcessor` at `p50 = 0.029 ms` / `p99 = 0.358 ms` (`rc2.8`; `0.371 ms` on `rc2.7`) `json_object` paired `draft=false` mask latency, `50/50` adversarial JSON/schema compliance (`0` dead-ends), and `24/24` exact `logprobs` (`0.0` FP64 error; `logprobs=true` + `thinking=on` intentionally keeps `draft=false` to guarantee exact forced-`</think>` budget-override `logprobs`). Optional binary weight-patch (`TF_DS_WSP_PATCH`) and bounded Rank-0 trace (`TF_DS_WSP_DUMP`) hooks default OFF (`0.0` FP32 diff across `9.7M` logits on `noop.wsp`). |
| Container runtime | **`podman`** | `--runtime podman\|docker` | Tested rootless runtime (`--ulimit memlock=-1`, CDI GPU spec); Docker with NVIDIA Container Toolkit works as an optional alternative. |
| Weight profile | **`direct-fp8-1214-37L`** | `WEIGHT_PROFILE` | `75.29 GiB/rank` Direct-FP8 MoE (`TFPW`) + `~9.2 GiB/rank` active EXL3 dense/`L20–L22` (`12.98 GiB/rank` pre-built `rank-cache/` on disk); best ground-truth 40-prompt PPL (`2.1371`, `−2.29%` vs pre-E-Means). |
| Native context length | **`1,048,576` (`1M`)** | `--context 1048576` / `TF_DS_WINDOW=1048576` | Matches `1214`'s full YaRN `1M` native window (prompt + reply). Must be identical on Rank 0 (`--context`) and both ranks (`TF_DS_WINDOW`). |
| Unified KV pool | **`1,572,864` (`1.5M`)** | `--pool 1572864` / `TF_DS_POOL=1572864` | Holds `1.5×` native `1M` context (`1,572,864` MLA tokens = `1.30 GiB/rank` at `890 B/tok`) while leaving **`18.03 / 17.06 GiB`** (Rank 0 / Rank 1) clean idle UMA with 2-GPU Vision DP2 (`17.91 / 18.71 GiB` with 18 `rc2.5` flags OFF). |
| `rc2.5` Prefill & Sparse-Index Speedups | **All 5 ON in recipe** (default OFF in binary) | `TF_DS_TOPK_RADIX_V2=1`, `TF_DS_TOPK_FUSED_GATHER=1`, `TF_DS_INDEX_SCORE_U32=1`, `TF_DS_SPARSE_MLA_EF=1`, `TF_DS_ENGRAM_ASYNC_COMM=1` | 1–2 pass warp-aggregated radix top-k (`n >= 4096`), fused gather-topk, 4-byte `u32` streaming evict-first (`.EF`) index scores, sparse MLA `.EF` write-out + ordered `REDUX`, and async Engram prefill comm: lifts `128K` (`142.9K`-tok natural corpus) cold prefill **`3,633.8 → 3,734.3 tok/s` (`+2.77%`, `−1,058 ms`)** and `8K–46.5K` by **`+1.76%` to `+1.94%`**. |
| `rc2.5` Decode, L2 Persist & PDL Speedups | **All 4 ON in recipe** (default OFF in binary) | `TF_DS_L2_PERSIST=1`, `TF_DS_TREE_PDL=1`, `TF_DS_LOOP_PDL=1`, `TF_DS_DENSE_V4=1` (+ `dsv41_dense3_v4.fatbin`) | Pins decode scratch inside a strict **`4 MiB`** persisting L2 slice (leaving `20 MiB` of GB10's `24 MiB` L2 unstarved), adds Blackwell Programmatic Dependent Launch (PDL) across tree & loop kernels, and activates 0-spill `dense3_v4` small-window decode: lifts long-context decode **`+2.15%` mean / `+2.71%` med** (`32K` up to `+5.07%`, `128K +2.38%..+3.10%`) and looped-depth decode **`+1.63%` mean** (`64L +4.13%/+2.30%`, `@auto +1.74%/+2.67%`). |
| `rc2.5` Host Cache, Tokenizer & Suffix Optimizations | **All 6 ON in recipe** (default OFF in binary) | `TF_DS_PROMPT_CACHE_TRIE=1`, `TF_DS_SPILL_TRIE=1`, `TF_DS_SLAB_FAST_PLACE=1`, `TF_DS_TOK_FAST=1`, `TF_DS_VISION_FAST=1`, `TF_DS_SUFFIX_FLAT=1` | Block-hashed prefix cache + `O(1)` dual-LRU, spill prefix trie, `O(K)` sorted-interval slab placement, fast BPE word cache + 16B SIMD JSON/zero-alloc SSE (`TF_DS_TOK_FAST`), ARM NEON/SVE2 image prep (`TF_DS_VISION_FAST`), and flat intrusive suffix lookup + `O(1)` graph-cache LRU (`TF_DS_SUFFIX_FLAT`): cuts `32K` (`252`-tok tail) warm TTFT **`317.8 → 277.8 ms` (`−12.6%`)**, `8K` (`450`-tok tail) warm TTFT **`329.4 → 320.0 ms` (`−2.9%`)**, and eliminates `O(N·L)` / `O(N²)` scaling cliffs. |
| `rc2.5` 2-GPU Data-Parallel Vision | **All 3 ON in recipe** (default OFF in binary) | `TF_DS_VISION_PAR_PREP=1`, `TF_DS_VISION_ASYNC=1`, `TF_DS_VISION_DP2=1` | Parallel multi-image host prep, pinned zero-sync uploads, and 2-GPU Data-Parallel ViT across both Sparks (32-byte tower SHA-256 boot handshake; requires `/model/model-vision.safetensors` on both nodes, standard when mounting `dense-overlay/` as `/model:ro`): cuts `17× 1080p` cold vision TTFT **`23,465 → 14,250 ms` (`−39.3%`, `1.65×` faster)** using `~1.65 GiB` UMA on Rank 1 (`TF_DS_VISION_DP2=0` reclaims that `1.65 GiB` on Rank 1). |
| UMA memory reclaim (`rc2.4+`) | **`NCCL_TRIM=1` + `MALLOC_TUNING=1`** | `ENGINE_NCCL_TRIM=1` (`NCCL_MAX_NCHANNELS=4`, `NCCL_BUFFSIZE=2097152`, `NCCL_PROTO=Simple`), `ENGINE_MALLOC_TUNING=1` (`MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072`) | Trims `/dev/zero` NCCL shmem (`1,353 → 234–244 MiB`/Spark) and caps runtime glibc arenas (`1,603 → 165 MiB` Rank 0; `[heap]` `2,257 → 420 MiB` Rank 1), reclaiming **`+3.25 GiB` cluster idle / `+4.39 GiB` cluster post-stress** at `< 0.7%` cold-prefill delta. |
| Agentic & AIO hardening (`rc2.4+`) | **All 4 ON in recipe** (default OFF in binary) | `TF_SERVER_KEEP_NONE_TOOLS=1`, `TF_SERVER_DSML_NESTED=1`, `TF_DS_PREIMAGE_MARK=1`, `TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000` | Preserves KV prefix cache on `tool_choice="none"` (`0 → 1,536` cached tok, `0` tool calls), prevents silent nested DSML truncation (`144/144` spaced, `150/150` unspaced, sync == SSE), snapshots pre-image text (`0 → 1,024` cached tok on image swap with `0` leakage), and bounds NVMe Engram AIO waits to 30s with `-EAGAIN` reap-retry. |
| Initial KV-slab headroom | **`16,384`** | `TF_DS_SLAB_INIT_HEADROOM=16384` | Caps upfront output reserve to `prompt_len + 16K` instead of full `max_tokens` (`131K`), cutting `bs=4` idle lockup **8×** (`33.33% → 4.17%`) with seamless on-demand grow & overlapping `DtoD` shift (`4× 290.6K` concurrent streams at `99.90%` cache reuse, `0` drops). Set `0` for legacy full-reserve behavior. |
| RAM prefix cache & grid | **`4 GiB` / `512` tok / decode-commit ON** | `TF_DS_PROMPT_CACHE_GIB=4`, `TF_DS_PROMPT_CACHE_GRID=512`, `TF_DS_DECODE_CACHE_COMMIT=1` | Demand-allocated SWA/raw prefix snapshots checkpointed at `512`-token grid crossings during decode (auto-skipped on hybrid `@auto` depth transitions to prevent cross-depth cache poisoning). |
| Prefill interleave | **`1024` / `50 ms`** | `TF_DS_PREFILL_INTERLEAVE_CHUNK=1024`, `TF_DS_PREFILL_INTERLEAVE_MS=50` | Keeps `bs=4` `40L` `12.2K` contended-prefill ITL under `500 ms` (`worst-stream overlap p95 = 386.7 ms`, `abs max = 422.5 ms`, `0/666 >= 500 ms`, `2,583 tok/s` prefill). **Fallback:** drop to `512` / `100` for heavy `bs=4` `D=2`/`D=3` or sustained `>12.2K` contended prefills if live ITL `p95 >= 500 ms`. |
| NVMe Spill (`rc2.6` 3FS Chunk-Slab) | **`128 GiB`** (`512 GiB` on 4 TB Sparks) / **`4096` min tok** | `TF_DS_SPILL_CHUNK_ENGINE=1`, `TF_DS_SPILL_CHUNK_AIO=1`, `TF_DS_SPILL_CHUNK_COMPACT=1`, `TF_DS_SPILL_GIB=128`, `TF_DS_SPILL_MIN_TOKENS=4096`, `--spill-min-tokens 4096`, `TF_DS_SPILL_ARM_CRC=1` | Pre-allocated chunk slabs + CRC32X WAL/ckpt + Podman-seccomp-safe raw Linux kernel AIO (`14.4×` faster `100K`-blk boot scan, `988 ms` at `512 GiB` physical [`1.05M` `512 KiB` block slots, `~1.09 GiB`/rank RSS], `3.10×` faster churn write commits, `1.81×` Podman / `1.98×` bare-metal faster `336K` cold `O_DIRECT` restores, `20 KiB` day-0 disk). `TF_DS_SPILL_GIB` caps physical `512 KiB` slab stride bytes directly (`+15.05%` alignment overhead stays inside the cap). Keep `128 GiB` on `1 TB` Sparks or if setting `TF_DS_SPILL_CHUNK_ENGINE=0`; raise to `512 GiB` (`--spill-min-free-gib 100`) on `4 TB` Sparks for multi-day retention. |
| MoE expert routing | **Lossless (`top_p = 1.0`)** | `MOE_TOP_P=1.0` | Never prunes top-6 routed experts; preserves full `1214` accuracy and `batch=1 == batch=4` token-identical greedy parity. |
| Parallel streams | **`4`** | `--parallel 4` / `TF_DS_STREAMS=4` | Default stack reaches `142.2 tok/s` agg (`35.6`/stream) greedy `T = 0` (`batch=1 == batch=4`); adding opt-in **`+ LiteTree-DSpark`** reaches `156.1 tok/s` agg (`39.0`/stream) on `T = 0.7` code (`v1214-spark-rc2.1`). |
| CUDA graph cache cap | **`512`** | `TF_DS_GRAPH_CAP=512` | Bounds CUDA graph memory cleanly across single-depth `D = 1` and multi-depth `D = 1 + 2` workloads. |
| Vision sidecar & patch LRU | **Enabled (`256 MiB` LRU)** | `TF_DS_VISION=1`, `TF_DS_VISION_PREP_CACHE=1`, `TF_DS_VISION_PREP_CACHE_MIB=256` | `32`-layer ViT (`<= 1,024` tokens/image) + `43/43` `gate.bias_vl` biases; Rank 0 SHA-256 patch LRU holds up to 24 max-patch 1080p frames (raise to `512` for 25–49 frames). Combined with KV prefix reuse (`15,360` / `16,384` cached tok), multi-turn `17× 1080p` replay reaches `22.5 s → 3.20 s → 1.49 s` end-to-end medians. |
| Adaptive looping (`D=1/2/3`) | **Opt-in (`D=1` default)** | `TF_DS_LOOP_AUTO_ONLY=1`, `TF_DS_LOOP_THINK_ONLY=1`, `TF_DS_LOOP_MIN_THINK_TOKENS=128` | Keeps everyday traffic at `40L` until paired with `adapters/sushi-dsv41-loop-v1`; when enabled, `@auto` runs `40L` on routine turns (`<128` think tok) and visible output while escalating to `52L` inside deep `<think>` spans. |
| GPU clock cap | **`2200 MHz`** | `nvidia-smi -lgc 0,2200` | Must match on both Sparks for synchronized TP2 RoCE barriers; cuts GPU power `−35%` and thermals `−12 °C` at `−0.6%` decode / `−4.5%` prefill vs stock boost. |

---

## 2. Exact `128.00 GiB` UMA Closure & Context / KV Pool Tradeoffs

Each DGX Spark has **`128.00 GiB` physical unified LPDDR5X** (`121.69 GiB` Linux-visible `MemTotal`; `256 GiB` cluster total across both nodes) shared by CPU, GPU, CUDA graphs, KV pool, prompt cache, and OS page cache.

### Exact Per-Spark UMA Breakdown (`v1214-spark-rc2.5`, `1M` Context, `1.5M` KV Pool, `0.00 GiB` Residual)

| Component | Rank 0 (Head) | Rank 1 (Worker) | Notes |
|---|---:|---:|---|
| Hardware-reserved memory | `6.31 GiB` | `6.31 GiB` | Difference between `128.00 GiB` physical RAM and `121.69 GiB` Linux `MemTotal` |
| Active resident weights | `84.50 GiB` | `84.50 GiB` | `75.29 GiB` Direct-FP8 MoE (`TFPW`) + `~9.2 GiB` active EXL3 dense/head/`L20–L22` loaded from `12.98 GiB` on-disk `rank-cache/` |
| Unified MLA KV pool (`1.5M` tokens) | `1.30 GiB` | `1.30 GiB` | `1,572,864 × 890 B = 1,335 MiB`/rank exact |
| Activation arena + non-ViT CUDA runtime/graphs/MTP/staging | `8.66 GiB` | `8.66 GiB` | `5.20 GiB` activation arena + `3.46 GiB` non-ViT CUDA runtime/graphs/MTP/staging (`94.46 GiB` symmetric non-ViT CUDA startup) |
| 32-layer ViT tower & staging (`TF_DS_VISION=1`, `DP2=1`) | `1.65 GiB` | `1.65 GiB` | `925.6 MiB` `model-vision.safetensors` + ViT workspace & async pinned staging (`= 96.11 GiB`/rank symmetric CUDA startup w/ DP2; on Rank 1, drops to `0.00 GiB` when `TF_DS_VISION_DP2=0`) |
| Linux OS, trimmed NCCL shmem (`244 MiB`) & host overhead | `7.55 GiB` | `8.52 GiB` | `ENGINE_NCCL_TRIM=1` trims `/dev/zero` NCCL shmem (`1,353 → 234–244 MiB`/Spark) |
| **Clean Idle `MemAvailable` (`rc2.5` w/ Vision DP2)** | **`18.03 GiB`** | **`17.06 GiB`** | **Total = `128.00 GiB` exact** (pre-allocation before on-demand `4 GiB` prompt cache & `0.25 GiB` ViT LRU grow; with 18 `rc2.5` flags OFF [`DP2=0`], clean idle is `17.91 / 18.71 GiB` — Rank 1 closes `6.31+94.46+0.00+8.52+18.71 = 128.00 GiB`, matching `rc2.4`'s `17.95 / 18.77 GiB`) |
| **Peak Worst-Case Stress `MemAvailable` (`rc2.5`, 17-suite certification)** | **`11.51 GiB`** | **`11.00 GiB`** | After full 17-suite certification incl. `4× 36.2K` concurrent long-context KV slab + `128K` cold prefill + `17× 1080p` 2-GPU Vision DP2 (**`2.2×` the `5.0 GiB` safety floor, `+6.0 GiB` headroom**; 18-flags-OFF baseline `11.74 / 12.49 GiB`) |

### Context & Cache Profiles

| Goal | `--context` (`TF_DS_WINDOW`) | `--pool` (`TF_DS_POOL`) | `TF_DS_PROMPT_CACHE_GIB` | `TF_DS_SPILL_GIB` | Tradeoff |
|---|---:|---:|---:|---:|---|
| **Recommended default (`1M` native)** | `1,048,576` | `1,572,864` | `4 GiB` | `128 GiB` (`512 GiB` on 4 TB Sparks) | Full native `1M` window, `18.03 / 17.06 GiB` (Rank 0 / Rank 1) clean idle UMA (`rc2.5`–`rc2.9` w/ 2-GPU Vision DP2; `17.91 / 18.71 GiB` with 18 `rc2.5` flags OFF), `4× 290.6K` concurrent streams verified at `99.90%` cache reuse (`TF_DS_SLAB_INIT_HEADROOM=16384`). On `4 TB` Sparks, raise `TF_DS_SPILL_GIB=512` ONLY with `TF_DS_SPILL_CHUNK_ENGINE=1` (`20 KiB` day-0 disk, `988 ms` boot recovery at full `512 GiB`). |
| **Heavy multi-agent concurrency (`512K` window, `2M` pool)** | `524,288` | `2,097,152` | `8 GiB` | `128 GiB` | Extra KV capacity for `4+` simultaneous long coding sessions; halves max single-turn context from `1M → 512K`. |
| **Desktop / GUI active (non-headless)** | `524,288` | `1,048,576` | `2 GiB` | `64 GiB` | Only if you cannot stop the desktop GUI (`~3–5 GiB` display overhead). Headless mode (`systemctl isolate multi-user.target`) is strongly recommended instead. |

> **Hard constraints (verified in TensorFold source):**
> - Always set `TF_DS_KV_SHARD=0` (replicated KV pool); sharding is not supported with NVMe Spill v2 here.
> - `TF_DS_WINDOW`, `TF_DS_POOL`, `TF_DS_PROMPT_CACHE_GRID`, `TF_DS_SPILL_MIN_TOKENS`, and `TF_DS_TFQ3_FP8_GU_OPT` must match identically on Rank 0 and Rank 1.
> - For `1M` context, all four RoPE tables (`rope-{plain,compressed}-{cos,sin}.f32`) must be `>= 134,486,144` bytes (shipped pre-built in `kit/`).
> - Never set `TF_RDMA_NAP_US=0` (raises `BadRdmaNap`; keep `500`), and keep `TF_DS_RDMA_CPUS=0` (pinning RDMA spin-poll to Grace Cortex-X925 regresses 4-stream decode and raises thermals `+4–11 °C`).
> - Upgrading the engine tag changes the NVMe Spill v2 compatibility digest (`storeCompat`), creating a fresh per-rank spill namespace — always restart Rank 0 and Rank 1 together.

---

## 3. Weight-Bit Allocation & Headroom Tradeoff

Resident weights combine `37` Direct-FP8 MoE layers (`TFPW`, `75.29 GiB/rank`, `2.56 bpw TFQ3`) + `EXL3` dense/attention/head/`L20–L22` (`~9.2 GiB/rank` active GPU memory = `~2.63 bpw` effective overall across `552B` resident weights, excluding `189.1 GiB`/node NVMe-streamed Engram). Notation: `(3,3)` = 3-bit gate/up (`W1/W3`) + 3-bit down (`W_down`).

**Exact 7-layer 4-bit `W_down` allocation (`L18, L19, L35, L36, L37, L38, L39`):**
- **`6` layers (`L18, L19, L35, L36, L37, L38`):** upgraded from uniform 4-bit LDLQ to **Meta FAIR E-Means** 4-bit centroids (`+0.00 GiB`, `+0.567 dB` SQNR across those 6 layers).
- **`1` layer (`L39`):** retained on uniform 4-bit LDLQ (already `34.3 dB` SQNR, where E-Means showed no additional gain).
- **`2` layers (`L15, L30`):** `(3,3)` 3-bit across all projections.
- **`28` layers (`L00–L14, L16–L17, L23–L29, L31–L34`):** 2-bit gate/up + 3-bit `W_down` (`2.33 bpw`).

| Bit-Allocation Variant (`1M` ctx, `1.5M` pool) | TFPW / Spark | RAM Cache | Idle `MemAvail` (R0 / R1) | `46.5K` / `128K` Prefill (`tok/s`) | `bs=4` Greedy (`tok/s` agg / per-stream) | `8K–64K` Mean KL | 40-Prompt KL / True NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 37L (`7` layers 3b, `30` layers 2.33b; `512K` ctx) | `72.39 GiB` | — | `19.9 / 20.2 GiB` | `3,620.8` / — | `142.9` (`35.7`/s) | `0.012508` | `0.038496` / — |
| + `7` layers 4-bit uniform `W_down` (`L18–19, L35–39`; `512K`) | `74.24 GiB` | — | `17.9 / 18.4 GiB` | `3,595.8` / — | `142.3` (`35.6`/s) | `0.010452` | `0.036491` / — |
| + `L15` `(3,3)` (`1M` ctx) | `74.77 GiB` | `4 GiB` | `16.3 / 16.6 GiB` | `3,560` / `3,801` | `143.0` (`35.8`/s) | **`0.009111`** | `0.034411` / — |
| + `L15, L30` `(3,3)` pre-E-Means (`1M` ctx) | `75.29 GiB` | `4 GiB` | `16.0 / 16.4 GiB` | `3,600.6` / `3,842.3` | `143.0` (`35.8`/s) | `0.009597` | `0.033645` / `0.78263` |
| **Shipped: `6` E-Means (`L18–19, L35–38`) + `L39` 4-bit LDLQ** | **`75.29 GiB`** | **`4 GiB`** | **`18.0 / 17.1 GiB`** *(rc2.5 DP2; `17.9 / 18.7` 18-off, `18.0 / 18.8` rc2.4)* | **`3,763.6` / `3,734.3`** *(rc2.5 `51.9K`/`142.9K` natural corpus)* | **`142.2`** (`35.6`/stream) | `0.009610` | **`0.033615` / `0.75944` (`PPL 2.137`)** |
| Heavy 5-layer `(3,3)` (`+L15,30,32,29,34`) | `76.88 GiB` | `2 GiB` | `14.2 / 14.6 GiB` | `3,605` / `3,832` | `140.2` (`35.1`/stream) | `0.009925` | `0.030454` / — |

**Key takeaway:** Upgrading the 6 critical `W_down` layers (`L18–L19, L35–L38`) to Meta FAIR E-Means (keeping `L39` on uniform 4-bit LDLQ) adds **`0.00 GiB`** extra weight memory, cuts 40-prompt ground-truth PPL by **`−2.29%`** (`2.187 → 2.137`), improves `4/5` domains, and preserves `4 GiB` RAM prefix caching plus `18.03 / 17.06 GiB` (Rank 0 / Rank 1) clean idle UMA headroom on `v1214-spark-rc2.5` (`17.91 / 18.71 GiB` with 18 `rc2.5` flags OFF).

---

## 4. Thinking Effort & Budget Guard Tradeoffs

`DeepSeek-V4.1-Flash-1214` supports controllable reasoning effort (`"none"` / `"low"` / `"high"` / `"max"`). Verified effort scaling on `AIME 2025 I` (`15` problems, `40L`):

| Effort Preset | Verified `AIME 2025 I` Score | Mean `<think>` Tokens | When to Use |
|---|---:|---:|---|
| `"none"` (`thinking=off`) | *(not used on AIME; `95.0%` IFEval pre-E-Means)* | `0` | Structured JSON extraction, fast rewrites, deterministic formatting. |
| `"low"` | **`15/15`** | `2,937` | Daily coding, interactive agent turns, fast debugging — crisp latency with strong reasoning. |
| `"high"` | **`14/15`** | `4,314` | Deeper multi-file refactors, architectural planning, subtle bug hunts. |
| `"max"` | **`15/15`** | `4,775` | Hard competition math, long-horizon multi-agent audits, formal/proof tasks. |

### Think Budget Guard (`TF_DS_THINK_BUDGET_GUARD=1`)

Keep `TF_DS_THINK_BUDGET_GUARD=1` (`TF_DS_THINK_RESERVE_FRAC_BPS=500`) enabled. It reserves at least `5%` (`>= 512` tokens) of `max_tokens` for the final visible answer after `</think>` so long reasoning chains never truncate mid-thought.

---

## 5. Adaptive Looping (`D = 1 / 2 / 3` & `@auto`) — Speed vs Intelligence Tradeoff

> **Status: Opt-in with bundled `adapters/sushi-dsv41-loop-v1/`.** Never load loop adapters trained on earlier DeepSeek-V4.1 checkpoint revisions (such as `1017`) onto `1214` weights (`spark-setup` rejects `1017` paths automatically).

### How 3-Depth Recurrence & `v1214-spark-rc2.3` Adaptive `@auto` Work

The recurrent loop executes Entry layers `L00–L23` once, loops Core layers `L24–L35` (`12` layers) `D` times (`D ∈ {1, 2, 3}` → `40L / 52L / 64L` total layers) with per-pass isolated SWA rings (`21.2 MiB/rank`), and finishes through Coda `L36–L39` once.

In **`v1214-spark-rc2.3`**, three environment flags make `"loop_mode": "auto"` fast for everyday traffic without penalizing routine turns or visible output (`T = 0` greedy, `read1(4096)`, `bs=1`, `n=1` spot checks):
- `TF_DS_LOOP_AUTO_ONLY=1`: scopes `TF_DS_LOOP_THINK_ONLY` and `TF_DS_LOOP_MIN_THINK_TOKENS` strictly to `"loop_mode": "auto"`, leaving explicit `"loop_depth": 2` (`52L`) and `"loop_depth": 3` (`64L`) 100% unchanged.
- `TF_DS_LOOP_MIN_THINK_TOKENS=128`: keeps `@auto` at fast `40L` during tokens `0..127` of `<think>`, escalating to `52L` only when reasoning reaches thinking token index `128`. On routine Python turns (`<128` think tokens), live `bs=1` throughput jumps **`84.89 → 109.72 tok/s` (`+29.2%`)** vs `always-52L auto` (`TF_DS_LOOP_THINK_ONLY=0`, `TF_DS_LOOP_MIN_THINK_TOKENS=0`; bit-exact `40L` output).
- `TF_DS_LOOP_THINK_ONLY=1`: downshifts `@auto` back to fast `40L` as soon as `</think>` closes, lifting visible post-`</think>` code output speed from **`80.29 → 103.32 tok/s` (`+28.7%` vs `always-52L auto`, `+28.8%` vs explicit `52L` `80.20 tok/s` visible)** while deep `<think>` runs at `52L` (`74.71 tok/s`; overall `1,600`-tok speed `82.30 tok/s` vs `79.35` / `79.38 tok/s` = `+3.7%`, with one `~76 ms` `</think>` burst overlap).
- **Mixed-depth `bs=4` safety verified (two distinct live runs):**
  - *Run A (non-escalating, `T = 0`, `TF_DS_TREE_SPEC=1` + `TF_DS_DECODE_CACHE_COMMIT=1`):* concurrent `40L + 52L + @auto` (routine) `+ @auto` (`effort="none"`) → `4/4` bit-exact `bs=4 == bs=1`.
  - *Run B (token-`128` escalation + cache isolation, `T = 0`):* concurrent `40L + 52L + @auto` (`effort="high"` escalation) `+ @auto` (`effort="none"`) → `4/4` bit-exact `bs=4 == bs=1` under `draft=false`. Under `draft=true`, batch-dependent speculative window width shifts the round crossing token `128` by `1–4` tokens, which can cause benign output trajectory divergence at the transition while keeping pure `40L`/`52L` prefix caches 100% isolated (`0` cache poisoning): a follow-up `52L` probe after a hybrid `5,610`-tok prompt + `768`-tok think `@auto` turn reuses `5,120` prompt-only cached tokens (`0` decode-checkpoint leakage).

### Verified Multi-Depth Latency & Throughput (`v1214-spark-rc2.1` + Opt-In `LiteTree-DSpark`)

| Depth (`D`) | Layer Visits | Relative Compute | Verify Forward `F(1) → F(16)` | `bs=1` Prose (`T=0.7`) | `AIME 2025 #11–#15` (`bs=4` agg / per-stream) | `GPQA Diamond 24` (`bs=4` agg / per-stream) |
|---|---:|---:|---:|---:|---:|---:|
| **`D = 1`** (default) | `40L` | `1.00×` | `21.60 → 74.17 ms` | **`62.4 tok/s`** | **`10/10` (`141.83` / `35.5` tok/s)** | **`22/24` (`131.55` / `32.9` tok/s)** |
| **`D = 2`** (opt-in) | `52L` | `1.30×` | `28.52 → 96.25 ms` | **`47.7 tok/s`** (`−24%`) | — | **`22/24` (`100.30` / `25.1` tok/s)** |
| **`D = 3`** (`Tree3=1`) | `64L` | `1.60×` | `34.94 → 124.96 ms` | **`38.7 tok/s`** (`−38%`) | **`10/10` (`86.84` / `21.7` tok/s)** | *(pre-LiteTree `22/24`)* |

**Tree speculation & determinism rules across depths:**
- Keep `TF_DS_TREE_MVT_KEYED=0` and `TF_DS_TREE_TAU=0.15` with calibrated MVT deltas (`275 / 327 / 600`) — verified `12/12` bit-exact deterministic across `D = 1, 2, 3` (`T = 0.7` & `1.0`) and token-exact greedy `T = 0` parity.
- For `D = 3` tree speculation, set `TF_DS_R63B_TREE3=1` *(frozen compiled engine flag name in `v1214-spark-rc2.9`, kept verbatim to match the binary)* together with `TF_DS_TREE_MVT_DEPTH=1`, `TF_DS_TREE_MVT_KEYED=0`, `TF_DS_TREE_MVT_ADAPTIVE=0`, `TF_DS_TREE_MVT_T3_BASE=3848`, and `TF_DS_TREE_MVT_T3_DELTA=600`.

---

## 6. Power, Thermals & Clock Locking (`nvidia-smi -lgc`)

Measured on `2× DGX Spark GB10` (both nodes MUST run the exact same clock cap so TP2 RoCEv2 collectives stay synchronized):

| Clock Cap (`nvidia-smi -lgc`) | Decode Delta vs Stock | Prefill Delta vs Stock | GPU Power Delta | Thermal Delta | Output Parity |
|---|---:|---:|---:|---:|---|
| Stock boost (unlocked) | Baseline | Baseline | Baseline | Baseline | Reference |
| **`2200 MHz`** *(recommended)* | `−0.6%` | `−4.5%` | **`−35%`** | **`−12 °C`** | Token-identical |
| `1800 MHz` *(quiet / eco)* | `−3.1%` | `−12.0%` | **`−55%`** | **`−15 °C`** | Token-identical |

---

## 7. Speculative Decoding Stack (`v1214-spark-rc2.9`)

Stacks three upgrades on top of Depth-1/2/3 MVT tree speculation (`TF_DS_TREE_TAU=0.15`, MVT deltas `275 / 327 / 600`) plus `v1214-spark-rc2.5`'s `4 MiB` persisting L2 (`TF_DS_L2_PERSIST=1`), Blackwell PDL (`TF_DS_TREE_PDL=1`, `TF_DS_LOOP_PDL=1`), `dense3_v4` (`TF_DS_DENSE_V4=1`), and `v1214-spark-rc2.8`'s 80-register Direct-FP8 MoE gate/up kernels (`TF_DS_TFQ3_FP8_GU_OPT=1`) and grammar-aware MTP speculation (`TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`). *(Note: `TF_DS_R66_HEDGE`, `TF_DS_R66_HEDGE_W`, and `TF_DS_R66_LITETREE_PATH` are frozen compiled engine flag names in `v1214-spark-rc2.9` kept verbatim to match the binary; in `scripts/config.env`, setting the recipe wrapper variable `LITETREE_PATH` automatically bind-mounts the host file and injects `TF_DS_R66_LITETREE_PATH` inside both containers.)*

- **`TF_DS_R66_HEDGE=1` (`TF_DS_R66_HEDGE_W=0.50`, on by default):** Lossless Keyed Gumbel Hedge synchronized with the CPU verifier's 53-bit SplitMix64 Gumbel draws (`TV = 0`).
- **`TF_DS_MARKOV_Q8=1` (on by default):** Fused INT8 Tensor-Core Markov scorer (`m16n8k32`), shrinking per-rank Markov head footprint `31.56 MiB → 16.06 MiB` (`< 24 MiB` GB10 L2) at `cos = 0.999986–0.999990`.
- **`LITETREE_PATH` → `TF_DS_R66_LITETREE_PATH` (opt-in; `adapters/litetree_dspark_v1.bin`, `457.7 KiB` BF16, `148.9 µs/round`):** Depth-conditioned residual tree rescorer (`−11.0%` held-out cross-entropy across `D = 1..3`), delivering **`1.032×`** 15-cell geomean decode speedup (`−1.0%` to `+12.4%`, peaking on reasoning code and `bs=4` `T = 1.0` prose), `−10.1%` E2E wall-clock on `GPQA Diamond 24`, token-exact `T = 0` greedy parity, and `12/12` bit-exact determinism across `D = 1, 2, 3`.
