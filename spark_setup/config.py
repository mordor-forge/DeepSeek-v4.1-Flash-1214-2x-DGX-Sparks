"""Configuration model, validation, and POSIX .env / JSON serialization."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .defaults import (
    DEFAULT_CARVEOUT_MIB,
    DEFAULT_CDI_GPU_DEVICE,
    DEFAULT_CONTAINER_NAME,
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_DECODE_CACHE_COMMIT,
    DEFAULT_DENSE_V4,
    DEFAULT_DRM_CARD,
    DEFAULT_ENGINE_MALLOC_TUNING,
    DEFAULT_ENGINE_NCCL_TRIM,
    DEFAULT_ENGRAM_AIO_TIMEOUT_MS,
    DEFAULT_ENGRAM_ASYNC_COMM,
    DEFAULT_GRAMMAR_SPEC,
    DEFAULT_GRAMMAR_SPEC_PRUNE,
    DEFAULT_GRAPH_CAP,
    DEFAULT_HF_WEIGHTS_REPO,
    DEFAULT_HOST,
    DEFAULT_IMAGE,
    DEFAULT_INDEX_SCORE_U32,
    DEFAULT_KV_POOL_TOKENS,
    DEFAULT_L2_PERSIST,
    DEFAULT_LOOP_AUTO_ONLY,
    DEFAULT_LOOP_DEPTH,
    DEFAULT_LOOP_MIN_THINK_TOKENS,
    DEFAULT_LOOP_MODE,
    DEFAULT_LOOP_MVT_T1,
    DEFAULT_LOOP_MVT_T2,
    DEFAULT_LOOP_MVT_T3,
    DEFAULT_LOOP_PDL,
    DEFAULT_LOOP_THINK_ONLY,
    DEFAULT_MASTER_ADDR,
    DEFAULT_MASTER_PORT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODE,
    DEFAULT_MOE_TOP_P,
    DEFAULT_NVME_SPILL_GIB,
    DEFAULT_OFFICIAL_ENGRAM_REPO,
    DEFAULT_PODMAN_SECURITY_OPT,
    DEFAULT_PORT,
    DEFAULT_PREFILL_INTERLEAVE_CHUNK,
    DEFAULT_PREFILL_INTERLEAVE_MS,
    DEFAULT_PREIMAGE_MARK,
    DEFAULT_PROMPT_CACHE_GIB,
    DEFAULT_PROMPT_CACHE_GRID,
    DEFAULT_PROMPT_CACHE_TRIE,
    DEFAULT_RDMA_GID_INDEX,
    DEFAULT_RDMA_HCAS,
    DEFAULT_REP_GUARD,
    DEFAULT_RUNTIME,
    DEFAULT_SERVED_NAME,
    DEFAULT_SERVER_DSML_HOLD_MAX_BYTES,
    DEFAULT_SERVER_DSML_NESTED,
    DEFAULT_SERVER_KEEP_NONE_TOOLS,
    DEFAULT_SERVER_SSE_DATA_KEEPALIVE_S,
    DEFAULT_SLAB_FAST_PLACE,
    DEFAULT_SLAB_INIT_HEADROOM,
    DEFAULT_SOCKET_IFNAME,
    DEFAULT_SPARSE_MLA_EF,
    DEFAULT_SPILL_CHUNK_AIO,
    DEFAULT_SPILL_CHUNK_COMPACT,
    DEFAULT_SPILL_CHUNK_ENGINE,
    DEFAULT_SPILL_MIN_TOKENS,
    DEFAULT_SPILL_TRIE,
    DEFAULT_STREAMS,
    DEFAULT_SUFFIX_FLAT,
    DEFAULT_TENSORFOLD_FORK_TAG,
    DEFAULT_TENSORFOLD_FORK_URL,
    DEFAULT_TFQ3_FP8_GU_OPT,
    DEFAULT_TOK_FAST,
    DEFAULT_TOPK_FUSED_GATHER,
    DEFAULT_TOPK_RADIX_V2,
    DEFAULT_TREE_PDL,
    DEFAULT_VISION_ASYNC,
    DEFAULT_VISION_DP2,
    DEFAULT_VISION_FAST,
    DEFAULT_VISION_PAR_PREP,
    DEFAULT_VISION_PREP_CACHE,
    DEFAULT_VISION_PREP_CACHE_MIB,
    DEFAULT_WEIGHT_PROFILE,
    DEFAULT_WORKER_ADDR,
    VALID_LOOP_DEPTHS,
    VALID_LOOP_MODES,
    VALID_MODES,
    VALID_PROMPT_CACHE_GRIDS,
    VALID_RUNTIMES,
    WEIGHT_PROFILES,
)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/@,-]+$")
_SAFE_IFACE_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_SAFE_USER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9._-]{0,63}$")
_CONTAMINATED_1017_RE = re.compile(r"(1017|r5[-_]?a(?:@300)?|r5a[-_]?000300)", re.IGNORECASE)


def _is_valid_host_or_ip(value: str) -> bool:
    if not value or any(c.isspace() for c in value):
        return False
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        pass
    return bool(re.match(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$", value))


def parse_worker_target(worker: str) -> tuple[str, str]:
    """Split 'user@host' into (user, host); if no '@', returns ('', host)."""
    if "@" in worker:
        user, host = worker.split("@", 1)
        return user, host
    return "", worker


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE shell env file without executing shell code."""
    values: dict[str, str] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected KEY=VALUE line, got {raw_line!r}")
        key, raw_val = line.split("=", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            raise ValueError(f"{path}:{lineno}: invalid variable name {key!r}")
        if not raw_val:
            values[key] = ""
            continue
        lexer = shlex.shlex(raw_val, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = "#"
        tokens = list(lexer)
        values[key] = tokens[0] if tokens else ""
    return values


def _env_quote(value: str) -> str:
    """Quote a value safely for POSIX sh sourcing, preserving $HOME expansion."""
    if value.startswith("$HOME/") and all(ch not in value for ch in ('"', "`", "\\", "\n", "\r")):
        return f'"{value}"'
    return shlex.quote(value)


def _as_bool(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _as_int(raw: Any, default: int) -> int:
    if raw is None or raw == "":
        return default
    return int(raw)


def _as_float(raw: Any, default: float) -> float:
    if raw is None or raw == "":
        return default
    return float(raw)


@dataclass
class ClusterConfig:
    """Full serving and deployment configuration for 2x DGX Spark 1214."""

    # Cluster & RoCEv2 dual-rail fabric
    ssh_user: str = "ubuntu"
    master_addr: str = DEFAULT_MASTER_ADDR
    worker_addr: str = DEFAULT_WORKER_ADDR
    master_port: int = DEFAULT_MASTER_PORT
    socket_ifname: str = DEFAULT_SOCKET_IFNAME
    rdma_hcas: str = DEFAULT_RDMA_HCAS
    rdma_gid_index: int = DEFAULT_RDMA_GID_INDEX

    # Container runtime (Podman default, Docker optional)
    container_runtime: str = DEFAULT_RUNTIME
    container_cmd: str = ""
    cdi_gpu_device: str = DEFAULT_CDI_GPU_DEVICE
    podman_security_opt: str = DEFAULT_PODMAN_SECURITY_OPT
    image: str = DEFAULT_IMAGE
    container_name: str = DEFAULT_CONTAINER_NAME
    tensorfold_fork_url: str = DEFAULT_TENSORFOLD_FORK_URL
    tensorfold_fork_tag: str = DEFAULT_TENSORFOLD_FORK_TAG

    # Recipe & HuggingFace weight staging
    weight_profile: str = DEFAULT_WEIGHT_PROFILE
    mode: str = DEFAULT_MODE
    hf_weights_repo: str = DEFAULT_HF_WEIGHTS_REPO
    engram_repo: str = DEFAULT_OFFICIAL_ENGRAM_REPO
    env_profile: str = "engine/env.direct-fp8-1214.example"

    # Serving parameters (v1214-spark-rc2.9: 1M ctx, 1.5M KV pool, 4 GiB RAM cache, 128 GiB chunk-slab NVMe spill, lossless MoE)
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    served_name: str = DEFAULT_SERVED_NAME
    api_key_file: str = "$HOME/.local/state/dsv41-1214/api-key"
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    kv_pool_tokens: int = DEFAULT_KV_POOL_TOKENS
    streams: int = DEFAULT_STREAMS
    max_tokens: int = DEFAULT_MAX_TOKENS
    prompt_cache_gib: int = DEFAULT_PROMPT_CACHE_GIB
    prompt_cache_grid: int = DEFAULT_PROMPT_CACHE_GRID
    decode_cache_commit: bool = DEFAULT_DECODE_CACHE_COMMIT
    slab_init_headroom: int = DEFAULT_SLAB_INIT_HEADROOM
    prefill_interleave_chunk: int = DEFAULT_PREFILL_INTERLEAVE_CHUNK
    prefill_interleave_ms: int = DEFAULT_PREFILL_INTERLEAVE_MS
    nvme_spill_gib: int = DEFAULT_NVME_SPILL_GIB
    spill_min_tokens: int = DEFAULT_SPILL_MIN_TOKENS
    moe_top_p: float = DEFAULT_MOE_TOP_P
    graph_cap: int = DEFAULT_GRAPH_CAP
    vision_enabled: bool = True
    vision_prep_cache: bool = DEFAULT_VISION_PREP_CACHE
    vision_prep_cache_mib: int = DEFAULT_VISION_PREP_CACHE_MIB
    engine_nccl_trim: bool = DEFAULT_ENGINE_NCCL_TRIM
    engine_malloc_tuning: bool = DEFAULT_ENGINE_MALLOC_TUNING
    tf_ds_engram_aio_timeout_ms: int = DEFAULT_ENGRAM_AIO_TIMEOUT_MS
    tf_server_keep_none_tools: bool = DEFAULT_SERVER_KEEP_NONE_TOOLS
    tf_server_dsml_nested: bool = DEFAULT_SERVER_DSML_NESTED
    tf_ds_preimage_mark: bool = DEFAULT_PREIMAGE_MARK
    tf_ds_topk_radix_v2: bool = DEFAULT_TOPK_RADIX_V2
    tf_ds_topk_fused_gather: bool = DEFAULT_TOPK_FUSED_GATHER
    tf_ds_index_score_u32: bool = DEFAULT_INDEX_SCORE_U32
    tf_ds_l2_persist: bool = DEFAULT_L2_PERSIST
    tf_ds_tree_pdl: bool = DEFAULT_TREE_PDL
    tf_ds_loop_pdl: bool = DEFAULT_LOOP_PDL
    tf_ds_prompt_cache_trie: bool = DEFAULT_PROMPT_CACHE_TRIE
    tf_ds_spill_trie: bool = DEFAULT_SPILL_TRIE
    tf_ds_slab_fast_place: bool = DEFAULT_SLAB_FAST_PLACE
    tf_ds_tok_fast: bool = DEFAULT_TOK_FAST
    tf_ds_vision_fast: bool = DEFAULT_VISION_FAST
    tf_ds_suffix_flat: bool = DEFAULT_SUFFIX_FLAT
    tf_ds_dense_v4: bool = DEFAULT_DENSE_V4
    tf_ds_sparse_mla_ef: bool = DEFAULT_SPARSE_MLA_EF
    tf_ds_vision_par_prep: bool = DEFAULT_VISION_PAR_PREP
    tf_ds_vision_async: bool = DEFAULT_VISION_ASYNC
    tf_ds_vision_dp2: bool = DEFAULT_VISION_DP2
    tf_ds_engram_async_comm: bool = DEFAULT_ENGRAM_ASYNC_COMM
    tf_ds_spill_chunk_engine: bool = DEFAULT_SPILL_CHUNK_ENGINE
    tf_ds_spill_chunk_aio: bool = DEFAULT_SPILL_CHUNK_AIO
    tf_ds_spill_chunk_compact: bool = DEFAULT_SPILL_CHUNK_COMPACT
    tf_ds_tfq3_fp8_gu_opt: bool = DEFAULT_TFQ3_FP8_GU_OPT
    tf_ds_grammar_spec: bool = DEFAULT_GRAMMAR_SPEC
    tf_ds_grammar_spec_prune: bool = DEFAULT_GRAMMAR_SPEC_PRUNE
    tf_server_dsml_hold_max_bytes: int = DEFAULT_SERVER_DSML_HOLD_MAX_BYTES
    tf_server_sse_data_keepalive_s: int = DEFAULT_SERVER_SSE_DATA_KEEPALIVE_S
    tf_ds_rep_guard: bool = DEFAULT_REP_GUARD

    # Storage paths on rank 0 (head Spark) — zero-build live HF layout
    r0_model_dir: str = "/srv/models/dsv41-1214-dense-overlay"
    r0_rank_cache_dir: str = "/srv/models/dsv41-1214-rank-cache"
    r0_engram_dir: str = "/srv/models/dsv41-1214-engram"
    r0_kit_dir: str = "/srv/models/dsv41-1214-kit"
    r0_spill_dir: str = "/srv/models/dsv41-1214-spill"

    # Storage paths on rank 1 (worker Spark) — identical dense-overlay/ + rank1of2-*.bin
    r1_model_dir: str = "/srv/models/dsv41-1214-dense-overlay"
    r1_rank_cache_dir: str = "/srv/models/dsv41-1214-rank-cache"
    r1_engram_dir: str = "/srv/models/dsv41-1214-engram"
    r1_kit_dir: str = "/srv/models/dsv41-1214-kit"
    r1_spill_dir: str = "/srv/models/dsv41-1214-spill"

    # Direct-FP8 weight, table, and optional LiteTree rescorer paths
    tffpw_dir: str = "/srv/models/dsv41-1214-tfpw"
    tfq3_tables_dir: str = "/srv/models/dsv41-1214-tables"
    litetree_path: str = ""

    # Experimental adaptive 3-depth looping (D = 1 / 2 / 3) — OFF by default
    experimental_looping: bool = False
    loop_mode: str = DEFAULT_LOOP_MODE
    loop_depth: int = DEFAULT_LOOP_DEPTH
    loop_adapter_dir: str = ""
    loop_auto_only: bool = DEFAULT_LOOP_AUTO_ONLY
    loop_think_only: bool = DEFAULT_LOOP_THINK_ONLY
    loop_min_think_tokens: int = DEFAULT_LOOP_MIN_THINK_TOKENS
    loop_think_escape: bool = True
    loop_replay_cut: bool = True
    loop_tree3: bool = True
    loop_mvt_t1_base: int = DEFAULT_LOOP_MVT_T1[0]
    loop_mvt_t1_delta: int = DEFAULT_LOOP_MVT_T1[1]
    loop_mvt_t2_base: int = DEFAULT_LOOP_MVT_T2[0]
    loop_mvt_t2_delta: int = DEFAULT_LOOP_MVT_T2[1]
    loop_mvt_t3_base: int = DEFAULT_LOOP_MVT_T3[0]
    loop_mvt_t3_delta: int = DEFAULT_LOOP_MVT_T3[1]

    # Optional spark-attic (GB10 display memory carveout) — OFF by default
    enable_carveout: bool = False
    drm_card: str = DEFAULT_DRM_CARD
    carveout_mib: int = DEFAULT_CARVEOUT_MIB

    @property
    def worker(self) -> str:
        if self.ssh_user:
            return f"{self.ssh_user}@{self.worker_addr}"
        return self.worker_addr

    @property
    def tfpw_container_mount(self) -> str:
        spec = WEIGHT_PROFILES.get(self.weight_profile)
        if spec and spec.tfpw_mount:
            return spec.tfpw_mount
        return "/tfpw"

    @property
    def rdma_hca_list(self) -> list[str]:
        return [h.strip() for h in self.rdma_hcas.split(",") if h.strip()]

    def expanded_api_key_file(self) -> Path:
        return Path(os.path.expandvars(os.path.expanduser(self.api_key_file)))

    def apply_model_root(self, model_root: str) -> None:
        """Set all rank 0, rank 1, Direct-FP8, and spill directories under a common base."""
        base = model_root.rstrip("/")
        self.r0_model_dir = f"{base}/dsv41-1214-dense-overlay"
        self.r0_rank_cache_dir = f"{base}/dsv41-1214-rank-cache"
        self.r0_engram_dir = f"{base}/dsv41-1214-engram"
        self.r0_kit_dir = f"{base}/dsv41-1214-kit"
        self.r0_spill_dir = f"{base}/dsv41-1214-spill"
        self.r1_model_dir = f"{base}/dsv41-1214-dense-overlay"
        self.r1_rank_cache_dir = f"{base}/dsv41-1214-rank-cache"
        self.r1_engram_dir = f"{base}/dsv41-1214-engram"
        self.r1_kit_dir = f"{base}/dsv41-1214-kit"
        self.r1_spill_dir = f"{base}/dsv41-1214-spill"
        self.tffpw_dir = f"{base}/dsv41-1214-tfpw"
        self.tfq3_tables_dir = f"{base}/dsv41-1214-tables"

    def validate(self) -> list[str]:
        """Return a list of validation errors (empty if valid)."""
        errors: list[str] = []
        if self.ssh_user and not _SAFE_USER_RE.match(self.ssh_user):
            errors.append(f"Invalid SSH_USER {self.ssh_user!r}")
        if not _is_valid_host_or_ip(self.master_addr):
            errors.append(f"Invalid MASTER_ADDR {self.master_addr!r}")
        if not _is_valid_host_or_ip(self.worker_addr):
            errors.append(f"Invalid WORKER address {self.worker_addr!r}")
        if not _is_valid_host_or_ip(self.host):
            errors.append(f"Invalid HOST {self.host!r}")
        if not (1 <= self.master_port <= 65535):
            errors.append(f"MASTER_PORT must be 1..65535, got {self.master_port}")
        if not (1 <= self.port <= 65535):
            errors.append(f"PORT must be 1..65535, got {self.port}")
        if not _SAFE_IFACE_RE.match(self.socket_ifname):
            errors.append(f"Invalid SOCKET_IFNAME {self.socket_ifname!r}")
        if not self.rdma_hca_list:
            errors.append("RDMA_HCAS must list at least one InfiniBand/RoCE HCA")
        for hca in self.rdma_hca_list:
            if not _SAFE_IFACE_RE.match(hca):
                errors.append(f"Invalid HCA name {hca!r}")
        if not (0 <= self.rdma_gid_index <= 15):
            errors.append(f"RDMA_GID_INDEX must be 0..15, got {self.rdma_gid_index}")
        if self.container_runtime not in VALID_RUNTIMES:
            errors.append(f"CONTAINER_RUNTIME must be one of {VALID_RUNTIMES}, got {self.container_runtime!r}")
        if self.mode not in VALID_MODES:
            errors.append(f"MODE must be one of {VALID_MODES}, got {self.mode!r}")
        if not self.image or any(c.isspace() for c in self.image):
            errors.append(f"Invalid IMAGE {self.image!r}")
        if not self.container_name or not _SAFE_TOKEN_RE.match(self.container_name):
            errors.append(f"Invalid CONTAINER_NAME {self.container_name!r}")
        if self.context_tokens < 4096:
            errors.append(f"CONTEXT_TOKENS must be >= 4096, got {self.context_tokens}")
        if self.kv_pool_tokens < self.context_tokens:
            errors.append(
                f"KV_POOL_TOKENS ({self.kv_pool_tokens}) must be >= CONTEXT_TOKENS ({self.context_tokens})"
            )
        if not (1 <= self.streams <= 16):
            errors.append(f"STREAMS must be 1..16, got {self.streams}")
        if self.prompt_cache_gib < 0:
            errors.append(f"PROMPT_CACHE_GIB must be >= 0, got {self.prompt_cache_gib}")
        if self.prompt_cache_grid not in VALID_PROMPT_CACHE_GRIDS:
            errors.append(
                f"PROMPT_CACHE_GRID must be one of {VALID_PROMPT_CACHE_GRIDS}, got {self.prompt_cache_grid}"
            )
        if self.slab_init_headroom < 0:
            errors.append(f"SLAB_INIT_HEADROOM must be >= 0, got {self.slab_init_headroom}")
        if self.prefill_interleave_chunk < 0 or (
            self.prefill_interleave_chunk > 0 and self.prefill_interleave_chunk % 2 != 0
        ):
            errors.append(
                f"PREFILL_INTERLEAVE_CHUNK must be 0 or an even integer, got {self.prefill_interleave_chunk}"
            )
        if self.prefill_interleave_ms < 0:
            errors.append(f"PREFILL_INTERLEAVE_MS must be >= 0, got {self.prefill_interleave_ms}")
        if self.nvme_spill_gib < 0:
            errors.append(f"NVME_SPILL_GIB must be >= 0, got {self.nvme_spill_gib}")
        if self.spill_min_tokens < 0:
            errors.append(f"SPILL_MIN_TOKENS must be >= 0, got {self.spill_min_tokens}")
        if self.vision_prep_cache_mib < 0:
            errors.append(f"VISION_PREP_CACHE_MIB must be >= 0, got {self.vision_prep_cache_mib}")
        if self.tf_ds_engram_aio_timeout_ms < 0:
            errors.append(
                f"TF_DS_ENGRAM_AIO_TIMEOUT_MS must be >= 0, got {self.tf_ds_engram_aio_timeout_ms}"
            )
        if self.tf_server_dsml_hold_max_bytes < 0:
            errors.append(
                f"TF_SERVER_DSML_HOLD_MAX_BYTES must be >= 0, got {self.tf_server_dsml_hold_max_bytes}"
            )
        if self.tf_server_sse_data_keepalive_s < 0:
            errors.append(
                f"TF_SERVER_SSE_DATA_KEEPALIVE_S must be >= 0, got {self.tf_server_sse_data_keepalive_s}"
            )
        if not (0.0 < self.moe_top_p <= 1.0):
            errors.append(f"MOE_TOP_P must be in (0.0, 1.0], got {self.moe_top_p}")
        if self.loop_mode not in VALID_LOOP_MODES:
            errors.append(f"LOOP_MODE must be one of {VALID_LOOP_MODES}, got {self.loop_mode!r}")
        if self.loop_depth not in VALID_LOOP_DEPTHS:
            errors.append(f"LOOP_DEPTH must be one of {VALID_LOOP_DEPTHS}, got {self.loop_depth}")
        if self.loop_min_think_tokens < 0:
            errors.append(f"LOOP_MIN_THINK_TOKENS must be >= 0, got {self.loop_min_think_tokens}")
        if self.experimental_looping:
            if self.loop_depth > 1 and not self.loop_adapter_dir:
                errors.append(
                    "LOOP_ADAPTER_DIR is required when EXPERIMENTAL_LOOPING=1 and LOOP_DEPTH >= 2 "
                    "(use adapters/sushi-dsv41-loop-v1 from the HF weight pack; never use 1017 adapters)."
                )
            if self.loop_adapter_dir and _CONTAMINATED_1017_RE.search(self.loop_adapter_dir):
                errors.append(
                    f"Refusing 1017 loop adapter path {self.loop_adapter_dir!r}: "
                    "adapters trained on earlier 1017 checkpoints MUST NOT be loaded on DeepSeek-V4.1-Flash-1214."
                )
            if self.loop_depth == 3 and self.loop_tree3:
                if not (1 <= self.loop_mvt_t3_base <= 4080):
                    errors.append(f"LOOP_MVT_T3_BASE must be 1..4080, got {self.loop_mvt_t3_base}")
                if not (1 <= self.loop_mvt_t3_delta <= 1023):
                    errors.append(f"LOOP_MVT_T3_DELTA must be 1..1023, got {self.loop_mvt_t3_delta}")
        elif self.loop_adapter_dir and _CONTAMINATED_1017_RE.search(self.loop_adapter_dir):
            errors.append(
                f"Refusing 1017 loop adapter path {self.loop_adapter_dir!r}: "
                "adapters trained on earlier 1017 checkpoints MUST NOT be loaded on DeepSeek-V4.1-Flash-1214."
            )
        if self.enable_carveout and self.carveout_mib <= 0:
            errors.append(f"CARVEOUT_MIB must be > 0, got {self.carveout_mib}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["worker"] = self.worker
        return d

    def to_env_text(self) -> str:
        """Render a clean, well-commented scripts/config.env file."""
        lines = [
            "# Generated by spark-setup for 2x NVIDIA DGX Spark (DeepSeek-V4.1-Flash-1214).",
            "# Never commit scripts/config.env or API keys.",
            "",
            "# Cluster & RoCEv2 dual-rail fabric",
            f"SSH_USER={_env_quote(self.ssh_user)}",
            f"WORKER={_env_quote(self.worker)}",
            f"MASTER_ADDR={_env_quote(self.master_addr)}",
            f"WORKER_ADDR={_env_quote(self.worker_addr)}",
            f"MASTER_PORT={_env_quote(str(self.master_port))}",
            f"SOCKET_IFNAME={_env_quote(self.socket_ifname)}",
            f"RDMA_HCAS={_env_quote(self.rdma_hcas)}",
            f"RDMA_GID_INDEX={_env_quote(str(self.rdma_gid_index))}",
            "",
            "# Container runtime: podman (default) or docker (optional) or auto",
            f"CONTAINER_RUNTIME={_env_quote(self.container_runtime)}",
            f"CONTAINER_CMD={_env_quote(self.container_cmd)}",
            f"CDI_GPU_DEVICE={_env_quote(self.cdi_gpu_device)}",
            f"PODMAN_SECURITY_OPT={_env_quote(self.podman_security_opt)}",
            f"IMAGE={_env_quote(self.image)}",
            f"CONTAINER_NAME={_env_quote(self.container_name)}",
            f"TENSORFOLD_FORK_URL={_env_quote(self.tensorfold_fork_url)}",
            f"TENSORFOLD_FORK_TAG={_env_quote(self.tensorfold_fork_tag)}",
            "",
            "# Recipe profile & HuggingFace weight sources",
            f"WEIGHT_PROFILE={_env_quote(self.weight_profile)}",
            f"MODE={_env_quote(self.mode)}",
            f"ENV_PROFILE={_env_quote(self.env_profile)}",
            f"HF_WEIGHTS_REPO={_env_quote(self.hf_weights_repo)}",
            f"ENGRAM_REPO={_env_quote(self.engram_repo)}",
            "",
            "# Serving defaults (v1214-spark-rc2.9: 1M ctx, 1.5M KV pool, 4 GiB RAM cache, 128 GiB chunk-slab NVMe spill)",
            f"HOST={_env_quote(self.host)}",
            f"PORT={_env_quote(str(self.port))}",
            f"SERVED_NAME={_env_quote(self.served_name)}",
            f"API_KEY_FILE={_env_quote(self.api_key_file)}",
            f"CONTEXT_TOKENS={_env_quote(str(self.context_tokens))}",
            f"KV_POOL_TOKENS={_env_quote(str(self.kv_pool_tokens))}",
            f"STREAMS={_env_quote(str(self.streams))}",
            f"MAX_TOKENS={_env_quote(str(self.max_tokens))}",
            f"PROMPT_CACHE_GIB={_env_quote(str(self.prompt_cache_gib))}",
            f"PROMPT_CACHE_GRID={_env_quote(str(self.prompt_cache_grid))}",
            f"DECODE_CACHE_COMMIT={_env_quote('1' if self.decode_cache_commit else '0')}",
            f"SLAB_INIT_HEADROOM={_env_quote(str(self.slab_init_headroom))}",
            f"PREFILL_INTERLEAVE_CHUNK={_env_quote(str(self.prefill_interleave_chunk))}",
            f"PREFILL_INTERLEAVE_MS={_env_quote(str(self.prefill_interleave_ms))}",
            f"NVME_SPILL_GIB={_env_quote(str(self.nvme_spill_gib))}",
            f"SPILL_MIN_TOKENS={_env_quote(str(self.spill_min_tokens))}",
            f"MOE_TOP_P={_env_quote(str(self.moe_top_p))}",
            f"GRAPH_CAP={_env_quote(str(self.graph_cap))}",
            f"VISION_ENABLED={_env_quote('1' if self.vision_enabled else '0')}",
            f"VISION_PREP_CACHE={_env_quote('1' if self.vision_prep_cache else '0')}",
            f"VISION_PREP_CACHE_MIB={_env_quote(str(self.vision_prep_cache_mib))}",
            f"ENGINE_NCCL_TRIM={_env_quote('1' if self.engine_nccl_trim else '0')}",
            f"ENGINE_MALLOC_TUNING={_env_quote('1' if self.engine_malloc_tuning else '0')}",
            f"TF_DS_ENGRAM_AIO_TIMEOUT_MS={_env_quote(str(self.tf_ds_engram_aio_timeout_ms))}",
            f"TF_SERVER_KEEP_NONE_TOOLS={_env_quote('1' if self.tf_server_keep_none_tools else '0')}",
            f"TF_SERVER_DSML_NESTED={_env_quote('1' if self.tf_server_dsml_nested else '0')}",
            f"TF_DS_PREIMAGE_MARK={_env_quote('1' if self.tf_ds_preimage_mark else '0')}",
            f"TF_DS_TOPK_RADIX_V2={_env_quote('1' if self.tf_ds_topk_radix_v2 else '0')}",
            f"TF_DS_TOPK_FUSED_GATHER={_env_quote('1' if self.tf_ds_topk_fused_gather else '0')}",
            f"TF_DS_INDEX_SCORE_U32={_env_quote('1' if self.tf_ds_index_score_u32 else '0')}",
            f"TF_DS_L2_PERSIST={_env_quote('1' if self.tf_ds_l2_persist else '0')}",
            f"TF_DS_TREE_PDL={_env_quote('1' if self.tf_ds_tree_pdl else '0')}",
            f"TF_DS_LOOP_PDL={_env_quote('1' if self.tf_ds_loop_pdl else '0')}",
            f"TF_DS_PROMPT_CACHE_TRIE={_env_quote('1' if self.tf_ds_prompt_cache_trie else '0')}",
            f"TF_DS_SPILL_TRIE={_env_quote('1' if self.tf_ds_spill_trie else '0')}",
            f"TF_DS_SLAB_FAST_PLACE={_env_quote('1' if self.tf_ds_slab_fast_place else '0')}",
            f"TF_DS_TOK_FAST={_env_quote('1' if self.tf_ds_tok_fast else '0')}",
            f"TF_DS_VISION_FAST={_env_quote('1' if self.tf_ds_vision_fast else '0')}",
            f"TF_DS_SUFFIX_FLAT={_env_quote('1' if self.tf_ds_suffix_flat else '0')}",
            f"TF_DS_DENSE_V4={_env_quote('1' if self.tf_ds_dense_v4 else '0')}",
            f"TF_DS_SPARSE_MLA_EF={_env_quote('1' if self.tf_ds_sparse_mla_ef else '0')}",
            f"TF_DS_VISION_PAR_PREP={_env_quote('1' if self.tf_ds_vision_par_prep else '0')}",
            f"TF_DS_VISION_ASYNC={_env_quote('1' if self.tf_ds_vision_async else '0')}",
            f"TF_DS_VISION_DP2={_env_quote('1' if self.tf_ds_vision_dp2 else '0')}",
            f"TF_DS_ENGRAM_ASYNC_COMM={_env_quote('1' if self.tf_ds_engram_async_comm else '0')}",
            f"TF_DS_SPILL_CHUNK_ENGINE={_env_quote('1' if self.tf_ds_spill_chunk_engine else '0')}",
            f"TF_DS_SPILL_CHUNK_AIO={_env_quote('1' if self.tf_ds_spill_chunk_aio else '0')}",
            f"TF_DS_SPILL_CHUNK_COMPACT={_env_quote('1' if self.tf_ds_spill_chunk_compact else '0')}",
            f"TF_DS_TFQ3_FP8_GU_OPT={_env_quote('1' if self.tf_ds_tfq3_fp8_gu_opt else '0')}",
            f"TF_DS_GRAMMAR_SPEC={_env_quote('1' if self.tf_ds_grammar_spec else '0')}",
            f"TF_DS_GRAMMAR_SPEC_PRUNE={_env_quote('1' if self.tf_ds_grammar_spec_prune else '0')}",
            f"TF_SERVER_DSML_HOLD_MAX_BYTES={_env_quote(str(self.tf_server_dsml_hold_max_bytes))}",
            f"TF_SERVER_SSE_DATA_KEEPALIVE_S={_env_quote(str(self.tf_server_sse_data_keepalive_s))}",
            f"TF_DS_REP_GUARD={_env_quote('1' if self.tf_ds_rep_guard else '0')}",
            "",
            "# Model artifacts on rank 0 (head Spark) — zero-build live HF layout",
            f"R0_MODEL_DIR={_env_quote(self.r0_model_dir)}",
            f"R0_RANK_CACHE_DIR={_env_quote(self.r0_rank_cache_dir)}",
            f"R0_ENGRAM_DIR={_env_quote(self.r0_engram_dir)}",
            f"R0_KIT_DIR={_env_quote(self.r0_kit_dir)}",
            f"R0_SPILL_DIR={_env_quote(self.r0_spill_dir)}",
            "",
            "# Model artifacts on rank 1 (worker Spark) — identical dense-overlay/ + rank1of2-*.bin",
            f"R1_MODEL_DIR={_env_quote(self.r1_model_dir)}",
            f"R1_RANK_CACHE_DIR={_env_quote(self.r1_rank_cache_dir)}",
            f"R1_ENGRAM_DIR={_env_quote(self.r1_engram_dir)}",
            f"R1_KIT_DIR={_env_quote(self.r1_kit_dir)}",
            f"R1_SPILL_DIR={_env_quote(self.r1_spill_dir)}",
            "",
            "# Direct-FP8 shards, tables & optional LiteTree-DSpark rescorer (same host path on both Sparks)",
            f"TFFPW_DIR={_env_quote(self.tffpw_dir)}",
            f"TFQ3_TABLES_DIR={_env_quote(self.tfq3_tables_dir)}",
            f"LITETREE_PATH={_env_quote(self.litetree_path)}",
            "",
            "# Experimental adaptive 3-depth looping (D = 1 / 2 / 3) — OFF by default",
            "# Requires adapters/sushi-dsv41-loop-v1 from the HF pack; NEVER load 1017 adapters.",
            f"EXPERIMENTAL_LOOPING={_env_quote('1' if self.experimental_looping else '0')}",
            f"LOOP_MODE={_env_quote(self.loop_mode)}",
            f"LOOP_DEPTH={_env_quote(str(self.loop_depth))}",
            f"LOOP_ADAPTER_DIR={_env_quote(self.loop_adapter_dir)}",
            f"LOOP_AUTO_ONLY={_env_quote('1' if self.loop_auto_only else '0')}",
            f"LOOP_THINK_ONLY={_env_quote('1' if self.loop_think_only else '0')}",
            f"LOOP_MIN_THINK_TOKENS={_env_quote(str(self.loop_min_think_tokens))}",
            f"LOOP_THINK_ESCAPE={_env_quote('1' if self.loop_think_escape else '0')}",
            f"LOOP_REPLAY_CUT={_env_quote('1' if self.loop_replay_cut else '0')}",
            f"LOOP_TREE3={_env_quote('1' if self.loop_tree3 else '0')}",
            f"LOOP_MVT_T1_BASE={_env_quote(str(self.loop_mvt_t1_base))}",
            f"LOOP_MVT_T1_DELTA={_env_quote(str(self.loop_mvt_t1_delta))}",
            f"LOOP_MVT_T2_BASE={_env_quote(str(self.loop_mvt_t2_base))}",
            f"LOOP_MVT_T2_DELTA={_env_quote(str(self.loop_mvt_t2_delta))}",
            f"LOOP_MVT_T3_BASE={_env_quote(str(self.loop_mvt_t3_base))}",
            f"LOOP_MVT_T3_DELTA={_env_quote(str(self.loop_mvt_t3_delta))}",
            "",
            "# Optional spark-attic (GB10 display memory carveout, ~1.75 GiB) — OFF by default",
            f"ENABLE_CARVEOUT={_env_quote('1' if self.enable_carveout else '0')}",
            f"DRM_CARD={_env_quote(self.drm_card)}",
            f"CARVEOUT_MIB={_env_quote(str(self.carveout_mib))}",
            "",
        ]
        return "\n".join(lines)

    @classmethod
    def from_env_dict(cls, raw: dict[str, str]) -> ClusterConfig:
        cfg = cls()
        if raw.get("WORKER"):
            u, h = parse_worker_target(raw["WORKER"])
            if u:
                cfg.ssh_user = u
            if h:
                cfg.worker_addr = h
        if raw.get("SSH_USER"):
            cfg.ssh_user = raw["SSH_USER"]
        if raw.get("WORKER_ADDR"):
            cfg.worker_addr = raw["WORKER_ADDR"]
        if raw.get("MASTER_ADDR"):
            cfg.master_addr = raw["MASTER_ADDR"]
        cfg.master_port = _as_int(raw.get("MASTER_PORT"), cfg.master_port)
        if raw.get("SOCKET_IFNAME"):
            cfg.socket_ifname = raw["SOCKET_IFNAME"]
        if raw.get("RDMA_HCAS"):
            cfg.rdma_hcas = raw["RDMA_HCAS"]
        cfg.rdma_gid_index = _as_int(raw.get("RDMA_GID_INDEX"), cfg.rdma_gid_index)

        # Runtime: CONTAINER_RUNTIME takes priority; legacy DOCKER_CMD supported cleanly
        if raw.get("CONTAINER_RUNTIME"):
            cfg.container_runtime = raw["CONTAINER_RUNTIME"].strip().lower()
        elif raw.get("DOCKER_CMD"):
            dcmd = raw["DOCKER_CMD"].strip()
            base = Path(dcmd).name.lower()
            if "podman" in base:
                cfg.container_runtime = "podman"
            elif "docker" in base:
                cfg.container_runtime = "docker"
            if dcmd not in ("podman", "docker"):
                cfg.container_cmd = dcmd
        if raw.get("CONTAINER_CMD"):
            cfg.container_cmd = raw["CONTAINER_CMD"]
        if raw.get("CDI_GPU_DEVICE"):
            cfg.cdi_gpu_device = raw["CDI_GPU_DEVICE"]
        if "PODMAN_SECURITY_OPT" in raw:
            cfg.podman_security_opt = raw["PODMAN_SECURITY_OPT"]
        if raw.get("IMAGE"):
            cfg.image = raw["IMAGE"]
        if raw.get("CONTAINER_NAME"):
            cfg.container_name = raw["CONTAINER_NAME"]
        if raw.get("TENSORFOLD_FORK_URL"):
            cfg.tensorfold_fork_url = raw["TENSORFOLD_FORK_URL"]
        if raw.get("TENSORFOLD_FORK_TAG"):
            cfg.tensorfold_fork_tag = raw["TENSORFOLD_FORK_TAG"]

        if raw.get("WEIGHT_PROFILE"):
            cfg.weight_profile = raw["WEIGHT_PROFILE"]
        if raw.get("MODE"):
            cfg.mode = raw["MODE"]
        if raw.get("ENV_PROFILE"):
            cfg.env_profile = raw["ENV_PROFILE"]
        if raw.get("HF_WEIGHTS_REPO"):
            cfg.hf_weights_repo = raw["HF_WEIGHTS_REPO"]
        if raw.get("ENGRAM_REPO"):
            cfg.engram_repo = raw["ENGRAM_REPO"]

        if raw.get("HOST"):
            cfg.host = raw["HOST"]
        cfg.port = _as_int(raw.get("PORT"), cfg.port)
        if raw.get("SERVED_NAME"):
            cfg.served_name = raw["SERVED_NAME"]
        if raw.get("API_KEY_FILE"):
            cfg.api_key_file = raw["API_KEY_FILE"]
        cfg.context_tokens = _as_int(raw.get("CONTEXT_TOKENS"), cfg.context_tokens)
        cfg.kv_pool_tokens = _as_int(raw.get("KV_POOL_TOKENS"), cfg.kv_pool_tokens)
        cfg.streams = _as_int(raw.get("STREAMS"), cfg.streams)
        cfg.max_tokens = _as_int(raw.get("MAX_TOKENS"), cfg.max_tokens)
        cfg.prompt_cache_gib = _as_int(raw.get("PROMPT_CACHE_GIB"), cfg.prompt_cache_gib)
        cfg.prompt_cache_grid = _as_int(raw.get("PROMPT_CACHE_GRID"), cfg.prompt_cache_grid)
        if "DECODE_CACHE_COMMIT" in raw:
            cfg.decode_cache_commit = _as_bool(raw["DECODE_CACHE_COMMIT"], cfg.decode_cache_commit)
        cfg.slab_init_headroom = _as_int(raw.get("SLAB_INIT_HEADROOM"), cfg.slab_init_headroom)
        cfg.prefill_interleave_chunk = _as_int(
            raw.get("PREFILL_INTERLEAVE_CHUNK"), cfg.prefill_interleave_chunk
        )
        cfg.prefill_interleave_ms = _as_int(raw.get("PREFILL_INTERLEAVE_MS"), cfg.prefill_interleave_ms)
        cfg.nvme_spill_gib = _as_int(raw.get("NVME_SPILL_GIB"), cfg.nvme_spill_gib)
        cfg.spill_min_tokens = _as_int(raw.get("SPILL_MIN_TOKENS"), cfg.spill_min_tokens)
        cfg.moe_top_p = _as_float(raw.get("MOE_TOP_P"), cfg.moe_top_p)
        cfg.graph_cap = _as_int(raw.get("GRAPH_CAP"), cfg.graph_cap)
        if "VISION_ENABLED" in raw:
            cfg.vision_enabled = _as_bool(raw["VISION_ENABLED"], cfg.vision_enabled)
        if "VISION_PREP_CACHE" in raw:
            cfg.vision_prep_cache = _as_bool(raw["VISION_PREP_CACHE"], cfg.vision_prep_cache)
        cfg.vision_prep_cache_mib = _as_int(raw.get("VISION_PREP_CACHE_MIB"), cfg.vision_prep_cache_mib)
        if "ENGINE_NCCL_TRIM" in raw:
            cfg.engine_nccl_trim = _as_bool(raw["ENGINE_NCCL_TRIM"], cfg.engine_nccl_trim)
        if "ENGINE_MALLOC_TUNING" in raw:
            cfg.engine_malloc_tuning = _as_bool(raw["ENGINE_MALLOC_TUNING"], cfg.engine_malloc_tuning)
        cfg.tf_ds_engram_aio_timeout_ms = _as_int(
            raw.get("TF_DS_ENGRAM_AIO_TIMEOUT_MS"), cfg.tf_ds_engram_aio_timeout_ms
        )
        cfg.tf_server_dsml_hold_max_bytes = _as_int(
            raw.get("TF_SERVER_DSML_HOLD_MAX_BYTES"), cfg.tf_server_dsml_hold_max_bytes
        )
        cfg.tf_server_sse_data_keepalive_s = _as_int(
            raw.get("TF_SERVER_SSE_DATA_KEEPALIVE_S"), cfg.tf_server_sse_data_keepalive_s
        )
        if "TF_SERVER_KEEP_NONE_TOOLS" in raw:
            cfg.tf_server_keep_none_tools = _as_bool(
                raw["TF_SERVER_KEEP_NONE_TOOLS"], cfg.tf_server_keep_none_tools
            )
        if "TF_SERVER_DSML_NESTED" in raw:
            cfg.tf_server_dsml_nested = _as_bool(raw["TF_SERVER_DSML_NESTED"], cfg.tf_server_dsml_nested)
        if "TF_DS_PREIMAGE_MARK" in raw:
            cfg.tf_ds_preimage_mark = _as_bool(raw["TF_DS_PREIMAGE_MARK"], cfg.tf_ds_preimage_mark)
        for env_key, attr in (
            ("TF_DS_TOPK_RADIX_V2", "tf_ds_topk_radix_v2"),
            ("TF_DS_TOPK_FUSED_GATHER", "tf_ds_topk_fused_gather"),
            ("TF_DS_INDEX_SCORE_U32", "tf_ds_index_score_u32"),
            ("TF_DS_L2_PERSIST", "tf_ds_l2_persist"),
            ("TF_DS_TREE_PDL", "tf_ds_tree_pdl"),
            ("TF_DS_LOOP_PDL", "tf_ds_loop_pdl"),
            ("TF_DS_PROMPT_CACHE_TRIE", "tf_ds_prompt_cache_trie"),
            ("TF_DS_SPILL_TRIE", "tf_ds_spill_trie"),
            ("TF_DS_SLAB_FAST_PLACE", "tf_ds_slab_fast_place"),
            ("TF_DS_TOK_FAST", "tf_ds_tok_fast"),
            ("TF_DS_VISION_FAST", "tf_ds_vision_fast"),
            ("TF_DS_SUFFIX_FLAT", "tf_ds_suffix_flat"),
            ("TF_DS_DENSE_V4", "tf_ds_dense_v4"),
            ("TF_DS_SPARSE_MLA_EF", "tf_ds_sparse_mla_ef"),
            ("TF_DS_VISION_PAR_PREP", "tf_ds_vision_par_prep"),
            ("TF_DS_VISION_ASYNC", "tf_ds_vision_async"),
            ("TF_DS_VISION_DP2", "tf_ds_vision_dp2"),
            ("TF_DS_ENGRAM_ASYNC_COMM", "tf_ds_engram_async_comm"),
            ("TF_DS_SPILL_CHUNK_ENGINE", "tf_ds_spill_chunk_engine"),
            ("TF_DS_SPILL_CHUNK_AIO", "tf_ds_spill_chunk_aio"),
            ("TF_DS_SPILL_CHUNK_COMPACT", "tf_ds_spill_chunk_compact"),
            ("TF_DS_TFQ3_FP8_GU_OPT", "tf_ds_tfq3_fp8_gu_opt"),
            ("TF_DS_GRAMMAR_SPEC", "tf_ds_grammar_spec"),
            ("TF_DS_GRAMMAR_SPEC_PRUNE", "tf_ds_grammar_spec_prune"),
            ("TF_DS_REP_GUARD", "tf_ds_rep_guard"),
        ):
            if env_key in raw:
                setattr(cfg, attr, _as_bool(raw[env_key], getattr(cfg, attr)))

        for env_key, attr in (
            ("R0_MODEL_DIR", "r0_model_dir"),
            ("R0_RANK_CACHE_DIR", "r0_rank_cache_dir"),
            ("R0_ENGRAM_DIR", "r0_engram_dir"),
            ("R0_KIT_DIR", "r0_kit_dir"),
            ("R0_SPILL_DIR", "r0_spill_dir"),
            ("R1_MODEL_DIR", "r1_model_dir"),
            ("R1_RANK_CACHE_DIR", "r1_rank_cache_dir"),
            ("R1_ENGRAM_DIR", "r1_engram_dir"),
            ("R1_KIT_DIR", "r1_kit_dir"),
            ("R1_SPILL_DIR", "r1_spill_dir"),
            ("TFFPW_DIR", "tffpw_dir"),
            ("TFQ3_TABLES_DIR", "tfq3_tables_dir"),
            ("LITETREE_PATH", "litetree_path"),
            ("LOOP_ADAPTER_DIR", "loop_adapter_dir"),
            ("DRM_CARD", "drm_card"),
        ):
            if env_key in raw and raw[env_key] != "":
                setattr(cfg, attr, raw[env_key])

        if "EXPERIMENTAL_LOOPING" in raw:
            cfg.experimental_looping = _as_bool(raw["EXPERIMENTAL_LOOPING"], cfg.experimental_looping)
        if raw.get("LOOP_MODE"):
            cfg.loop_mode = raw["LOOP_MODE"]
        cfg.loop_depth = _as_int(raw.get("LOOP_DEPTH"), cfg.loop_depth)
        if "LOOP_AUTO_ONLY" in raw:
            cfg.loop_auto_only = _as_bool(raw["LOOP_AUTO_ONLY"], cfg.loop_auto_only)
        if "LOOP_THINK_ONLY" in raw:
            cfg.loop_think_only = _as_bool(raw["LOOP_THINK_ONLY"], cfg.loop_think_only)
        cfg.loop_min_think_tokens = _as_int(raw.get("LOOP_MIN_THINK_TOKENS"), cfg.loop_min_think_tokens)
        if "LOOP_THINK_ESCAPE" in raw:
            cfg.loop_think_escape = _as_bool(raw["LOOP_THINK_ESCAPE"], cfg.loop_think_escape)
        if "LOOP_REPLAY_CUT" in raw:
            cfg.loop_replay_cut = _as_bool(raw["LOOP_REPLAY_CUT"], cfg.loop_replay_cut)
        if "LOOP_TREE3" in raw:
            cfg.loop_tree3 = _as_bool(raw["LOOP_TREE3"], cfg.loop_tree3)
        cfg.loop_mvt_t1_base = _as_int(raw.get("LOOP_MVT_T1_BASE"), cfg.loop_mvt_t1_base)
        cfg.loop_mvt_t1_delta = _as_int(raw.get("LOOP_MVT_T1_DELTA"), cfg.loop_mvt_t1_delta)
        cfg.loop_mvt_t2_base = _as_int(raw.get("LOOP_MVT_T2_BASE"), cfg.loop_mvt_t2_base)
        cfg.loop_mvt_t2_delta = _as_int(raw.get("LOOP_MVT_T2_DELTA"), cfg.loop_mvt_t2_delta)
        cfg.loop_mvt_t3_base = _as_int(raw.get("LOOP_MVT_T3_BASE"), cfg.loop_mvt_t3_base)
        cfg.loop_mvt_t3_delta = _as_int(raw.get("LOOP_MVT_T3_DELTA"), cfg.loop_mvt_t3_delta)

        if "ENABLE_CARVEOUT" in raw:
            cfg.enable_carveout = _as_bool(raw["ENABLE_CARVEOUT"], cfg.enable_carveout)
        cfg.carveout_mib = _as_int(raw.get("CARVEOUT_MIB"), cfg.carveout_mib)
        return cfg

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> ClusterConfig:
        cfg = cls()
        valid_fields = set(asdict(cfg).keys())
        for k, v in data.items():
            if k == "worker" and isinstance(v, str):
                u, h = parse_worker_target(v)
                if u and "ssh_user" not in data:
                    cfg.ssh_user = u
                if h and "worker_addr" not in data:
                    cfg.worker_addr = h
                continue
            if k not in valid_fields:
                raise ValueError(f"Unknown config field: {k!r}")
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def load(cls, path: Path) -> ClusterConfig:
        if path.suffix.lower() == ".json":
            return cls.from_json_dict(json.loads(path.read_text(encoding="utf-8")))
        return cls.from_env_dict(parse_env_file(path))

    def save_env(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(self.to_env_text(), encoding="utf-8")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
