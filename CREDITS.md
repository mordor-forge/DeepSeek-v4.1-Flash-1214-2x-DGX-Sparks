# Credits & Acknowledgments

This release stands on the shoulders of open-source systems engineers, model creators, and researchers. Listed in order of impact on this project:

1. **Antirez & DwarfStar** — Our deepest personal and technical gratitude. Antirez's vertical, single-model optimization philosophy and the ideas explored around DwarfStar sparked the very first breakthroughs that led to this entire `2× DGX Spark` effort.
2. **TensorFold & Ash Hart (Bertholomus)** — Massive thanks for building TensorFold, the native Zig + CUDA `sm_121` serving engine, TP2 rank-cache architecture, mixed-pack BF16 linear path, and Direct-FP8 TFPW runtime that make `DeepSeek-V4.1-Flash-1214` fly on two DGX Sparks.
3. **DeepSeek AI & [3FS](https://github.com/deepseek-ai/3FS)** — For releasing [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) under MIT and designing an open-weight architecture (64-head MLA + Sparse Indexer + 384 routed + 1 shared MoE + Engram + 3-step MTP Markov draft heads) that makes frontier-class 1M-context inference genuinely runnable on `2× DGX Spark`, as well as open-sourcing **3FS**, whose chunk-engine and direct-AIO primitives inspired our native Zig chunk-slab NVMe KV spill engine in `v1214-spark-rc2.6`.
4. **Sushi Engine** — Appreciation for the initial looped-transformer ideas that inspired our early recurrence experiments, even though our native multi-depth implementation (`D = 1 / 2 / 3`, isolated per-pass SWA rings, adaptive `@auto` escalation, and `D = 3` tree verification) evolved substantially from there.
5. **Shipped Papers & Evaluations**
   - **QuIP# / QTIP** (Tseng et al.) — Hadamard incoherence processing, LDLQ Hessian-weighted quantization, and trellis coding underlying our causal sub-block BEAM LDLQ quantizer.
   - **E-Means** (Meta FAIR) — 4-bit centroid quantization driving the Direct-E4M3 `W_down` lookup table on `L18–L19, L35–L38` (`+0.567 dB` across 6 critical layers, `−2.29%` ground-truth 40-prompt PPL).
   - **DeepSeek MTP Markov Draft Heads (`1214`) / DSpark** — Native multi-token speculative drafting over the 3-layer MTP Markov draft heads.
   - **Marginal Value Theory (MVT) / Tree Speculation** — Cost-aware dynamic tree construction and verification (`TF_DS_TREE_MVT=1`, `TF_DS_TREE_PATH_SAMPLE=1`, `TF_DS_TREE_MAPPED_TOPK=1`).
   - **SoloSpec** (NVLabs) — Temperature-aware speculative decoding insights inspiring our lossless Keyed Gumbel Hedge (`TF_DS_R66_HEDGE=1`, zero-TV probability conservation) and depth-conditioned `LiteTree-DSpark` BF16 rescorer (`TF_DS_R66_LITETREE_PATH`).
   - **Evaluation Suites (`IFEval`, `ChartQA`, `RULER`, `BFCL v3`, and Google DeepMind `gbench`)** — Open evaluation benchmarks used to verify instruction following, vision (`ChartQA`), long-context needle retrieval (`64K–128K`), and tool-calling fidelity.
6. **Additional Upstream Components**
   - **ExLlamaV3 (`turboderp`)** — We still rely directly on the `EXL3 mul1` trellis format and codebook (`CODEBOOK_SCALE = 1.24371088`) on the `~9.2 GiB/rank` active dense attention projections, Lightning Indexer, `layers.{1,14}.engram.wkv` (`K=5 mul1`), `lm_head`, and `L20–L22`.
   - **Mia-AiLab** — Acknowledged for our initial `2× DGX Spark` starting recipe ([`MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)) and for the MIT-licensed [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) dense/head base (where retained in the overlay).
