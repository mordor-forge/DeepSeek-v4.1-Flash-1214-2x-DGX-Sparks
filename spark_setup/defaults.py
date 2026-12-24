"""Canonical defaults, thresholds, and verified profiles for 2x DGX Spark 1214."""
from __future__ import annotations

from dataclasses import dataclass

# Exit codes for CLI and doctor
EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_WARN_STRICT = 3

# Versioned certified environment manifest reference
DEFAULT_MANIFEST_RELEASE_ID = "v1214-spark-rc2.9"

# Default container runtime: Podman first, Docker optional
DEFAULT_RUNTIME = "podman"
VALID_RUNTIMES = ("podman", "docker", "auto")
DEFAULT_CDI_GPU_DEVICE = "nvidia.com/gpu=all"
DEFAULT_PODMAN_SECURITY_OPT = "label=disable"

# Pinned TensorFold fork reference (audited v1214-spark-rc2.9 release tag)
DEFAULT_TENSORFOLD_FORK_URL = "https://github.com/Gdetrane/TensorFold.git"
DEFAULT_TENSORFOLD_FORK_TAG = "v1214-spark-rc2.9"
DEFAULT_TENSORFOLD_FORK_COMMIT = "a4eb8a21a75fe58af2036e6d9a7822417cd2e003"
DEFAULT_IMAGE = "localhost/tensorfold-dsv41:v1214-spark-rc2.9"
DEFAULT_CONTAINER_NAME = "tensorfold-dsv41-1214"
AUDITED_EXTERNAL_FATBIN_COUNT = 12
CONTAINERFILE_MAPPED_FATBIN_COUNT = 11

# Verified production recipe defaults (Direct-FP8 2.56 bpw 37L + E-Means 4-bit LUT)
DEFAULT_WEIGHT_PROFILE = "direct-fp8-1214-37L"
DEFAULT_MODE = "direct-fp8"
VALID_MODES = ("direct-fp8", "exl3")

# Live HuggingFace repo IDs (plug-and-play Direct-FP8 weight pack + official Engram source)
DEFAULT_HF_WEIGHTS_REPO = "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8"
DEFAULT_OFFICIAL_ENGRAM_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HF_PACK_TOTAL_FILES = 338
HF_PACK_HASHED_FILES = 336
HF_PACKAGE_SUBDIRS = (
    "tables",
    "kit",
    "dense-overlay",
    "rank-cache",
    "tfpw",
)
HF_OPTIONAL_ADAPTER_SUBDIR = "adapters/sushi-dsv41-loop-v1"
HF_OPTIONAL_LITETREE_FILE = "adapters/litetree_dspark_v1.bin"
OFFICIAL_ENGRAM_SHARDS = (
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
)
OFFICIAL_ENGRAM_FILES = (
    *OFFICIAL_ENGRAM_SHARDS,
    "model.safetensors.index.json",
)
DENSE_OVERLAY_VISION_SHARD = "model-vision.safetensors"
RANK0_CACHE_GLOB = "rank0of2-*.bin"
RANK1_CACHE_GLOB = "rank1of2-*.bin"

# Serving defaults (v1214-spark-rc2.9: native 1M context, 4.19M KV pool, 3 GiB RAM cache, 128 GiB chunk-slab NVMe spill; raise to 512 GiB on 4 TB Sparks)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8888
DEFAULT_SERVED_NAME = "DeepSeek-V4.1-Flash-1214"
DEFAULT_CONTEXT_TOKENS = 1048576
DEFAULT_KV_POOL_TOKENS = 4194304
DEFAULT_STREAMS = 4
DEFAULT_MAX_TOKENS = 32768
DEFAULT_PROMPT_CACHE_GIB = 3
DEFAULT_PROMPT_CACHE_GRID = 512
VALID_PROMPT_CACHE_GRIDS = (256, 512, 1024, 2048)
DEFAULT_DECODE_CACHE_COMMIT = True
DEFAULT_VISION_PREP_CACHE = True
DEFAULT_VISION_PREP_CACHE_MIB = 256
DEFAULT_PREFILL_INTERLEAVE_CHUNK = 1024
DEFAULT_PREFILL_INTERLEAVE_MS = 50
DEFAULT_SLAB_INIT_HEADROOM = 16384
DEFAULT_NVME_SPILL_GIB = 128
MAX_LEGACY_POSIX_SPILL_GIB = 128
DEFAULT_SPILL_MIN_FREE_GIB: int | None = None  # None -> engine compiled default (50 GiB); set 100 for 512 GiB guard
ENGINE_DEFAULT_SPILL_MIN_FREE_GIB = 50
RECOMMENDED_SPILL_MIN_FREE_GIB = 100
DEFAULT_SPILL_MIN_TOKENS = 4096
DEFAULT_MOE_TOP_P = 1.0
DEFAULT_GRAPH_CAP = 512

# Env vars cleared cleanly when NVME_SPILL_GIB=0 (keeping TF_DS_SPILL_GIB=0 explicit)
SPILL_DISABLE_CLEAR_KEYS = (
    "TF_DS_SPILL_DIR",
    "TF_DS_SPILL_MIN_FREE_GIB",
    "TF_DS_SPILL_MIN_TOKENS",
    "TF_DS_SPILL_STAGING_MIB",
    "TF_DS_SPILL_ARM_CRC",
    "TF_DS_SPILL_SLICED_CRC",
    "TF_DS_SPILL_PROFITABILITY_GATE",
    "TF_DS_SPILL_GATE_MIN_REUSE_HITS",
    "TF_DS_SPILL_URING",
    "TF_DS_SPILL_CHUNK_ENGINE",
    "TF_DS_SPILL_CHUNK_AIO",
    "TF_DS_SPILL_CHUNK_COMPACT",
    "TF_DS_SPILL_TRIE",
    "TF_DS_SPILL_QUOTA",
    "TF_SPILL_TURNS",
    "TF_SPILL_FLUSH_MS",
)

# Verified v1214-spark-rc2.4 memory-reclaim & agentic/AIO hardening defaults
DEFAULT_ENGINE_NCCL_TRIM = True
DEFAULT_ENGINE_MALLOC_TUNING = True
DEFAULT_ENGRAM_AIO_TIMEOUT_MS = 30000
DEFAULT_SERVER_KEEP_NONE_TOOLS = True
DEFAULT_SERVER_DSML_NESTED = True
DEFAULT_PREIMAGE_MARK = True

# Verified v1214-spark-rc2.5 Blackwell sm_121, algorithmic & 2-GPU Vision DP2 optimization defaults
DEFAULT_TOPK_RADIX_V2 = True
DEFAULT_TOPK_FUSED_GATHER = True
DEFAULT_INDEX_SCORE_U32 = True
DEFAULT_L2_PERSIST = True
DEFAULT_TREE_PDL = True
DEFAULT_LOOP_PDL = True
DEFAULT_PROMPT_CACHE_TRIE = True
DEFAULT_SPILL_TRIE = True
DEFAULT_SLAB_FAST_PLACE = True
DEFAULT_TOK_FAST = True
DEFAULT_VISION_FAST = True
DEFAULT_SUFFIX_FLAT = True
DEFAULT_DENSE_V4 = True
DEFAULT_SPARSE_MLA_EF = True
DEFAULT_VISION_PAR_PREP = True
DEFAULT_VISION_ASYNC = True
DEFAULT_VISION_DP2 = True
DEFAULT_ENGRAM_ASYNC_COMM = True

# Verified v1214-spark-rc2.6 3FS-inspired chunk-slab NVMe spill engine defaults (set 0 for legacy POSIX store)
DEFAULT_SPILL_CHUNK_ENGINE = True
DEFAULT_SPILL_CHUNK_AIO = True
DEFAULT_SPILL_CHUNK_COMPACT = True

# Verified v1214-spark-rc2.8 80-reg Direct-FP8 GU decode & grammar-aware MTP speculative decoding defaults
DEFAULT_TFQ3_FP8_GU_OPT = True
DEFAULT_GRAMMAR_SPEC = True
DEFAULT_GRAMMAR_SPEC_PRUNE = True

# Verified v1214-spark-rc2.9 DSML streaming hold-cap, route-safe OpenAI SSE keepalive & repetition circuit breaker defaults
DEFAULT_SERVER_DSML_HOLD_MAX_BYTES = 131072
DEFAULT_SERVER_SSE_DATA_KEEPALIVE_S = 15
DEFAULT_REP_GUARD = True
DEFAULT_REP_GUARD_MIN_TOKENS = 192
DEFAULT_REP_GUARD_MIN_REPS = 8

# RoCEv2 dual-rail defaults (RFC 5737 TEST-NET-2 placeholders; replace with your direct-attach QSFP IPv4s)
DEFAULT_MASTER_ADDR = "198.51.100.10"
DEFAULT_WORKER_ADDR = "198.51.100.11"
DEFAULT_MASTER_PORT = 29620
DEFAULT_SOCKET_IFNAME = "enp1s0f1np1"
DEFAULT_RDMA_HCAS = "rocep1s0f1,roceP2p1s0f1"
DEFAULT_RDMA_GID_INDEX = 3

# Experimental adaptive 3-depth looping (D = 1 / 2 / 3) defaults (OFF by default)
VALID_LOOP_MODES = ("off", "auto", "always")
VALID_LOOP_DEPTHS = (1, 2, 3)
DEFAULT_LOOP_MODE = "off"
DEFAULT_LOOP_DEPTH = 1
DEFAULT_LOOP_AUTO_ONLY = True
DEFAULT_LOOP_THINK_ONLY = True
DEFAULT_LOOP_MIN_THINK_TOKENS = 128
DEFAULT_LOOP_MVT_T1 = (2700, 275)
DEFAULT_LOOP_MVT_T2 = (3320, 327)
DEFAULT_LOOP_MVT_T3 = (3848, 600)

# Optional GB10 display-memory carveout reclaim (TF_CUDA_CARVEOUT=1) defaults
DEFAULT_DRM_CARD = "/dev/dri/card0"
DEFAULT_CARVEOUT_MIB = 1792

# Minimum system & storage thresholds for doctor (aligned with manifests/certified-v1214-spark-rc2.9.json)
MIN_DGX_OS_VERSION = (7, 2, 0)
RECOMMENDED_DGX_OS_VERSION = (7, 6, 0)
MIN_KERNEL_VERSION = (6, 14, 0)
MIN_DRIVER_VERSION = (580, 0, 0)
CERTIFIED_DRIVER_VERSION = (580, 178, 4)
MIN_CUDA_VERSION = (12, 8)
CERTIFIED_CUDA_VERSION = (13, 0)
MIN_PYTHON_VERSION = (3, 10)
CERTIFIED_PYTHON_VERSION = (3, 12, 3)
MIN_HUGGINGFACE_HUB_VERSION = (0, 34)
MIN_UMA_TOTAL_GIB = 115.0
MIN_IDLE_MEM_AVAIL_GIB = 95.0
WARN_RUNNING_MEM_AVAIL_GIB = 10.0
MAX_CLOCK_DELTA_MHZ = 50
RECOMMENDED_GPU_CLOCK_CAP_MHZ = 2200
MIN_ROCE_RATE_GBPS = 100.0
RECOMMENDED_MTU = 4096
CERTIFIED_MTU = 4200

# Storage requirements (GiB) per node (rank-split steady state, excl. OS/container/download cache)
WEIGHTS_FOOTPRINT_GIB = 90.0  # 75.29 GiB TFPW + 12.98 GiB rank-cache + 0.97 dense-overlay + 0.62 kit + 0.13 adapters
ENGRAM_FOOTPRINT_GIB = 189.1  # Official DeepSeek-V4.1-Flash-1214 shards 47-48
NVME_SPILL_DEFAULT_GIB = 128.0
STORAGE_HEADROOM_GIB = 20.0
HEAD_PEAK_DISK_GIB = 510.4  # Exact: 407.12 steady state + 15.0 image + 88.28 temp Rank-1 download (plan ~513 GiB incl. repo/buffer)


@dataclass(frozen=True)
class WeightProfileSpec:
    """Describes a verified weight pack profile."""

    name: str
    mode: str
    env_profile: str
    tfpw_mount: str
    tfpw_gib: float
    default_context: int
    default_kv_pool: int
    default_prompt_cache_gib: int
    supports_looping: bool
    status: str
    description: str


WEIGHT_PROFILES: dict[str, WeightProfileSpec] = {
    "direct-fp8-1214-37L": WeightProfileSpec(
        name="direct-fp8-1214-37L",
        mode="direct-fp8",
        env_profile="engine/env.direct-fp8-1214.example",
        tfpw_mount="/tfpw",
        tfpw_gib=75.29,
        default_context=1048576,
        default_kv_pool=4194304,
        default_prompt_cache_gib=3,
        supports_looping=True,
        status="recommended",
        description=(
            "Recommended plug-and-play Direct-FP8 pack: 2.56 bpw 37L MoE (Meta FAIR E-Means 4-bit LUT) "
            "+ pre-built TP2 EXL3 rank-cache + v1214-spark-rc2.9 Blackwell sm_121, 80-reg Direct-FP8 GU, grammar-aware MTP spec, 2-GPU Vision DP2, 3FS chunk-slab spill & DSML/repetition guards @ native 1M ctx"
        ),
    ),
    "exl3": WeightProfileSpec(
        name="exl3",
        mode="exl3",
        env_profile="engine/env.direct-fp8-1214.example",
        tfpw_mount="",
        tfpw_gib=95.9,
        default_context=524288,
        default_kv_pool=1048576,
        default_prompt_cache_gib=0,
        supports_looping=False,
        status="baseline",
        description="Pure EXL3 v3 2.9 bpw baseline (~95.9 GiB/rank, tighter UMA headroom)",
    ),
}
