"""Podman-default + Docker-optional container command builders and lifecycle helpers."""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import (
    ClusterConfig,
    infer_runtime_flavor_from_cmd,
    normalize_env_override_value,
    parse_env_file,
    resolve_env_profile_path,
    validate_runtime_pair,
)
from .defaults import SPILL_DISABLE_CLEAR_KEYS
from .ssh import (
    CommandResult,
    CommandRunner,
    build_posix_exec_script,
    build_ssh_raw_argv,
    posix_join,
    posix_quote,
    run_remote_posix,
    run_stream_pipeline,
)


@dataclass(frozen=True)
class ResolvedRuntime:
    """Resolved container runtime flavor ('podman' or 'docker') and executable."""

    flavor: str  # "podman" | "docker"
    executable: str


@dataclass(frozen=True)
class ImageTransferSpec:
    """Structured Head->Worker container image transfer pipeline."""

    image_tag: str
    worker: str
    save_argv: tuple[str, ...]
    load_ssh_argv: tuple[str, ...]
    pipeline_display: str


@dataclass(frozen=True)
class ImageCheckResult:
    """Result of checking whether a container image exists on Head or Worker."""

    node: str
    image: str
    present: bool
    ssh_ok: bool = True
    runtime_ok: bool = True
    detail: str = ""


def format_http_url(host: str, port: int, path: str = "", *, for_local_probe: bool = False) -> str:
    """Build an IPv6- and wildcard-safe HTTP URL (brackets IPv6 literals cleanly)."""
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if for_local_probe:
        if h == "0.0.0.0":
            h = "127.0.0.1"
        elif h == "::":
            h = "::1"
    if ":" in h:
        h = f"[{h}]"
    return f"http://{h}:{port}{path}"


def resolve_runtime(
    requested: str = "podman",
    *,
    explicit_cmd: str = "",
    which_fn: Callable[[str], str | None] = shutil.which,
) -> ResolvedRuntime:
    """Resolve runtime with unified Podman-default / Docker-optional contract.

    Enforces ``validate_runtime_pair`` so contradictory ``CONTAINER_RUNTIME`` +
    ``CONTAINER_CMD`` combinations (or commands containing whitespace) fail fast.
    """
    err = validate_runtime_pair(requested, explicit_cmd)
    if err:
        raise ValueError(err)

    req = requested.strip().lower()
    cmd = explicit_cmd.strip()
    if cmd:
        if req in ("podman", "docker"):
            return ResolvedRuntime(flavor=req, executable=cmd)
        inferred = infer_runtime_flavor_from_cmd(cmd)
        if inferred is not None:
            return ResolvedRuntime(flavor=inferred, executable=cmd)
        if which_fn("podman"):
            return ResolvedRuntime(flavor="podman", executable=cmd)
        if which_fn("docker"):
            return ResolvedRuntime(flavor="docker", executable=cmd)
        return ResolvedRuntime(flavor="podman", executable=cmd)

    if req == "auto":
        if which_fn("podman"):
            return ResolvedRuntime(flavor="podman", executable="podman")
        if which_fn("docker"):
            return ResolvedRuntime(flavor="docker", executable="docker")
        return ResolvedRuntime(flavor="podman", executable="podman")
    return ResolvedRuntime(flavor=req, executable=req)


def runtime_gpu_flags(cfg: ClusterConfig, runtime: ResolvedRuntime) -> list[str]:
    """Return runtime-specific GPU passthrough and device flags."""
    flags: list[str] = []
    if runtime.flavor == "podman":
        flags.extend(["--device", cfg.cdi_gpu_device])
        if cfg.podman_security_opt:
            flags.extend(["--security-opt", cfg.podman_security_opt])
    else:
        flags.extend(["--gpus", "all"])
    if cfg.enable_carveout:
        flags.extend(["--device", cfg.drm_card])
    return flags


def build_common_container_flags(cfg: ClusterConfig, runtime: ResolvedRuntime) -> list[str]:
    """Return shared container flags across rank 0 and rank 1."""
    return [
        *runtime_gpu_flags(cfg, runtime),
        "--ipc=host",
        "--network",
        "host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "--cap-add",
        "IPC_LOCK",
        "--device",
        "/dev/infiniband",
    ]


def load_env_profile_map(
    cfg: ClusterConfig,
    *,
    repo_root: Path | None = None,
) -> tuple[Path | None, dict[str, str]]:
    """Resolve and parse ``cfg.env_profile``; fails fast if configured and missing/unreadable."""
    if not cfg.env_profile or not cfg.env_profile.strip():
        return None, {}
    prof_path = resolve_env_profile_path(cfg.env_profile, repo_root=repo_root)
    if prof_path is None or not prof_path.is_file() or not os.access(prof_path, os.R_OK):
        raise FileNotFoundError(
            f"ENV_PROFILE is missing or unreadable: {prof_path or cfg.env_profile} "
            "(refusing silent launch without verified production profile)."
        )
    if cfg.mode == "exl3":
        return prof_path, {}
    return prof_path, parse_env_file(prof_path)


def build_serving_env_map(
    cfg: ClusterConfig,
    *,
    repo_root: Path | None = None,
) -> dict[str, str]:
    """Merge base env profile + verified v1214-spark-rc2.9 serving overrides."""
    env: dict[str, str] = {}

    # 1. Fail-fast ENV_PROFILE loading (never silently drop the production profile)
    _, profile_vars = load_env_profile_map(cfg, repo_root=repo_root)
    env.update(profile_vars)

    # 2. Core RDMA, NCCL, and v1214-spark-rc2.9 serving pool env vars
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TENSORFOLD_CUDA_KERNELS": "/kit/aot",
            "NCCL_SOCKET_IFNAME": cfg.socket_ifname,
            "NCCL_IB_HCA": cfg.rdma_hcas,
            "NCCL_IB_GID_INDEX": str(cfg.rdma_gid_index),
            "NCCL_NET_PLUGIN": "spcx",
            "TF_RDMA_GID_INDEX": str(cfg.rdma_gid_index),
            "TF_RDMA_IDLE_S": "2",
            "TF_RDMA_NAP_US": "500",
            "TF_DS_RDMA_CPUS": "0",
            "TF_DS_REPLAY_FLOOR": "1",
            "TF_DS_STREAMS": str(cfg.streams),
            "TF_DS_TREE_MAX_STREAMS": str(min(cfg.streams, 4)),
            "TF_DS_POOL": str(cfg.kv_pool_tokens),
            "TF_DS_WINDOW": str(cfg.context_tokens),
            "TF_DS_KV_SHARD": "0",
            "TF_DS_ROUND_ROWS": "16",
            "TF_DS_PROMPT_WINDOW_ROWS": "128",
            "TF_DS_PROMPT_CACHE_GIB": str(cfg.prompt_cache_gib),
            "TF_DS_PROMPT_CACHE_GRID": str(cfg.prompt_cache_grid),
            "TF_DS_DECODE_CACHE_COMMIT": "1" if cfg.decode_cache_commit else "0",
            "TF_DS_SLAB_INIT_HEADROOM": str(cfg.slab_init_headroom),
            "TF_DS_PREFILL_INTERLEAVE_CHUNK": str(cfg.prefill_interleave_chunk),
            "TF_DS_PREFILL_INTERLEAVE_MS": str(cfg.prefill_interleave_ms),
            "TF_DS_VISION": "1" if cfg.vision_enabled else "0",
            "TF_DS_VISION_PREP_CACHE": "1" if (cfg.vision_enabled and cfg.vision_prep_cache) else "0",
            "TF_DS_VISION_PREP_CACHE_MIB": str(cfg.vision_prep_cache_mib),
            "TF_DS_ENGRAM_AIO_TIMEOUT_MS": str(cfg.tf_ds_engram_aio_timeout_ms),
            "TF_SERVER_KEEP_NONE_TOOLS": "1" if cfg.tf_server_keep_none_tools else "0",
            "TF_SERVER_DSML_NESTED": "1" if cfg.tf_server_dsml_nested else "0",
            "TF_DS_PREIMAGE_MARK": "1" if cfg.tf_ds_preimage_mark else "0",
            "TF_DS_TOPK_RADIX_V2": "1" if cfg.tf_ds_topk_radix_v2 else "0",
            "TF_DS_TOPK_FUSED_GATHER": "1" if cfg.tf_ds_topk_fused_gather else "0",
            "TF_DS_INDEX_SCORE_U32": "1" if cfg.tf_ds_index_score_u32 else "0",
            "TF_DS_L2_PERSIST": "1" if cfg.tf_ds_l2_persist else "0",
            "TF_DS_TREE_PDL": "1" if cfg.tf_ds_tree_pdl else "0",
            "TF_DS_LOOP_PDL": "1" if cfg.tf_ds_loop_pdl else "0",
            "TF_DS_PROMPT_CACHE_TRIE": "1" if cfg.tf_ds_prompt_cache_trie else "0",
            "TF_DS_SPILL_TRIE": "1" if cfg.tf_ds_spill_trie else "0",
            "TF_DS_SLAB_FAST_PLACE": "1" if cfg.tf_ds_slab_fast_place else "0",
            "TF_DS_TOK_FAST": "1" if cfg.tf_ds_tok_fast else "0",
            "TF_DS_VISION_FAST": "1" if (cfg.vision_enabled and cfg.tf_ds_vision_fast) else "0",
            "TF_DS_SUFFIX_FLAT": "1" if cfg.tf_ds_suffix_flat else "0",
            "TF_DS_DENSE_V4": "1" if cfg.tf_ds_dense_v4 else "0",
            "TF_DS_SPARSE_MLA_EF": "1" if cfg.tf_ds_sparse_mla_ef else "0",
            "TF_DS_VISION_PAR_PREP": "1" if (cfg.vision_enabled and cfg.tf_ds_vision_par_prep) else "0",
            "TF_DS_VISION_ASYNC": "1" if (cfg.vision_enabled and cfg.tf_ds_vision_async) else "0",
            "TF_DS_VISION_DP2": "1" if (cfg.vision_enabled and cfg.tf_ds_vision_dp2) else "0",
            "TF_DS_ENGRAM_ASYNC_COMM": "1" if cfg.tf_ds_engram_async_comm else "0",
            "TF_DS_TFQ3_FP8_GU_OPT": "1" if cfg.tf_ds_tfq3_fp8_gu_opt else "0",
            "TF_DS_GRAMMAR_SPEC": "1" if cfg.tf_ds_grammar_spec else "0",
            "TF_DS_GRAMMAR_SPEC_PRUNE": "1" if cfg.tf_ds_grammar_spec_prune else "0",
            "TF_SERVER_DSML_HOLD_MAX_BYTES": str(cfg.tf_server_dsml_hold_max_bytes),
            "TF_SERVER_SSE_DATA_KEEPALIVE_S": str(cfg.tf_server_sse_data_keepalive_s),
            "TF_DS_REP_GUARD": "1" if cfg.tf_ds_rep_guard else "0",
        }
    )

    if cfg.tf_ds_rep_guard:
        env["TF_DS_REP_GUARD_MIN_TOKENS"] = str(cfg.tf_ds_rep_guard_min_tokens)
        env["TF_DS_REP_GUARD_MIN_REPS"] = str(cfg.tf_ds_rep_guard_min_reps)
    else:
        env.pop("TF_DS_REP_GUARD_MIN_TOKENS", None)
        env.pop("TF_DS_REP_GUARD_MIN_REPS", None)

    # 2b. Verified v1214-spark-rc2.4 UMA memory reclaim (NCCL shmem trim + glibc malloc arena cap)
    if cfg.engine_nccl_trim:
        env.setdefault("NCCL_MAX_NCHANNELS", "4")
        env.setdefault("NCCL_BUFFSIZE", "2097152")
        env.setdefault("NCCL_PROTO", "Simple")
    else:
        env.pop("NCCL_MAX_NCHANNELS", None)
        env.pop("NCCL_BUFFSIZE", None)
        env.pop("NCCL_PROTO", None)

    if cfg.engine_malloc_tuning:
        env.setdefault("MALLOC_ARENA_MAX", "2")
        env.setdefault("MALLOC_MMAP_THRESHOLD_", "131072")
        env.setdefault("MALLOC_TRIM_THRESHOLD_", "131072")
    else:
        env.pop("MALLOC_ARENA_MAX", None)
        env.pop("MALLOC_MMAP_THRESHOLD_", None)
        env.pop("MALLOC_TRIM_THRESHOLD_", None)

    # 3. Direct-FP8 weight mount path
    if cfg.mode != "exl3":
        env["TF_DS_TFQ3_DIR"] = "/tfq3"
        env["TF_DS_TFQ3_FP8_DIR"] = cfg.tfpw_container_mount
        env.setdefault("TF_DS_TFQ3_LAYERS", "0-19,23-39")
        env.setdefault("TF_DS_TFQ3_SHARED_JOIN", "1")

    # 4. Lossless MoE routing (top_p=1.0 default: omit TF_DS_EXPERT_TOPP so exact top-6 routing holds)
    if cfg.moe_top_p < 1.0:
        env["TF_DS_EXPERT_TOPP"] = format(cfg.moe_top_p, ".12g")
    else:
        env.pop("TF_DS_EXPERT_TOPP", None)

    # 5. NVMe Spill v2 tier (v1214-spark-rc2.6 3FS-inspired chunk-slab engine + kernel AIO, symmetric 4096-tok floor)
    if cfg.nvme_spill_gib > 0:
        env.update(
            {
                "TF_DS_ENGINE_ID": f"tensorfold@{cfg.tensorfold_fork_tag}",
                "TF_DS_RECIPE_PATCHES": cfg.weight_profile,
                "TF_DS_MODEL_REVISION": f"{cfg.served_name},quant={cfg.weight_profile}",
                "TF_DS_ENGRAM_REVISION": f"{cfg.engram_repo}@engram",
                "TF_DS_SPILL_DIR": "/spill",
                "TF_DS_SPILL_GIB": str(cfg.nvme_spill_gib),
                "TF_DS_SPILL_MIN_TOKENS": str(cfg.spill_min_tokens),
                "TF_DS_SPILL_STAGING_MIB": "128",
                "TF_DS_SPILL_ARM_CRC": "1",
                "TF_DS_SPILL_SLICED_CRC": "1",
                "TF_DS_SPILL_PROFITABILITY_GATE": "1",
                "TF_DS_SPILL_GATE_MIN_REUSE_HITS": "2",
                "TF_DS_SPILL_URING": "0",
                "TF_DS_SPILL_CHUNK_ENGINE": "1" if cfg.tf_ds_spill_chunk_engine else "0",
                "TF_DS_SPILL_CHUNK_AIO": "1" if cfg.tf_ds_spill_chunk_aio else "0",
                "TF_DS_SPILL_CHUNK_COMPACT": "1" if cfg.tf_ds_spill_chunk_compact else "0",
            }
        )
        if cfg.spill_min_free_gib is not None:
            env["TF_DS_SPILL_MIN_FREE_GIB"] = str(cfg.spill_min_free_gib)
        else:
            env.pop("TF_DS_SPILL_MIN_FREE_GIB", None)
    else:
        for k in SPILL_DISABLE_CLEAR_KEYS:
            env.pop(k, None)
        env["TF_DS_SPILL_GIB"] = "0"

    # 6. Optional LiteTree-DSpark tree rescorer (adapters/litetree_dspark_v1.bin)
    if cfg.litetree_path:
        env["TF_DS_R66_LITETREE_PATH"] = "/litetree/litetree_dspark_v1.bin"
    else:
        env.pop("TF_DS_R66_LITETREE_PATH", None)

    # 7. Experimental Adaptive 3-Depth Looping (D = 1 / 2 / 3) — explicit opt-in only
    if cfg.experimental_looping and cfg.loop_depth >= 2:
        effective_mode = cfg.loop_mode if cfg.loop_mode in ("auto", "always") else "auto"
        env.update(
            {
                "TF_DS_LOOP_DIR": "/loop-adapter",
                "TF_DS_LOOP_MODE": effective_mode,
                "TF_DS_LOOP_DEPTH": str(cfg.loop_depth),
                "TF_DS_LOOP_AUTO_ONLY": "1" if cfg.loop_auto_only else "0",
                "TF_DS_LOOP_THINK_ONLY": "1" if cfg.loop_think_only else "0",
                "TF_DS_LOOP_MIN_THINK_TOKENS": str(cfg.loop_min_think_tokens),
                "TF_DS_LOOP_THINK_ESCAPE": "1" if cfg.loop_think_escape else "0",
                "TF_DS_LOOP_REPLAY_CUT": "1" if cfg.loop_replay_cut else "0",
                "TF_DS_TREE_SPEC": "1",
                "TF_DS_TREE_TEMP_ONLY": "1",
                "TF_DS_TREE_MAX_STREAMS": str(min(cfg.streams, 4)),
                "TF_DS_TREE_MVT": "1",
                "TF_DS_TREE_MVT_KEYED": "0",
                "TF_DS_TREE_MVT_ADAPTIVE": "0",
                "TF_DS_TREE_MVT_DEPTH": "1",
                "TF_DS_TREE_MVT_T1_BASE": str(cfg.loop_mvt_t1_base),
                "TF_DS_TREE_MVT_T1_DELTA": str(cfg.loop_mvt_t1_delta),
                "TF_DS_TREE_MVT_T2_BASE": str(cfg.loop_mvt_t2_base),
                "TF_DS_TREE_MVT_T2_DELTA": str(cfg.loop_mvt_t2_delta),
            }
        )
        if cfg.loop_depth == 3 and cfg.loop_tree3:
            env.update(
                {
                    "TF_DS_R63B_TREE3": "1",
                    "TF_DS_TREE_MVT_T3_BASE": str(cfg.loop_mvt_t3_base),
                    "TF_DS_TREE_MVT_T3_DELTA": str(cfg.loop_mvt_t3_delta),
                }
            )
        else:
            env["TF_DS_R63B_TREE3"] = "0"
    else:
        for k in (
            "TF_DS_LOOP_DIR",
            "TF_DS_LOOP_MODE",
            "TF_DS_LOOP_DEPTH",
            "TF_DS_LOOP_AUTO_ONLY",
            "TF_DS_LOOP_THINK_ONLY",
            "TF_DS_LOOP_MIN_THINK_TOKENS",
            "TF_DS_LOOP_THINK_ESCAPE",
            "TF_DS_LOOP_REPLAY_CUT",
            "TF_DS_R63B_TREE3",
        ):
            env.pop(k, None)

    # 8. Optional GB10 display-memory carveout (TF_CUDA_CARVEOUT=1)
    if cfg.enable_carveout:
        env["TF_CUDA_CARVEOUT"] = "1"
        env["TF_CUDA_CARVEOUT_MIB"] = str(cfg.carveout_mib)
        env["TF_DRM_CARD"] = cfg.drm_card
    else:
        env.pop("TF_CUDA_CARVEOUT", None)

    # 9. Additional profile overrides from scripts/config.env (TF_*, NCCL_*, MALLOC_*)
    if cfg.env_overrides:
        for k, v in cfg.env_overrides.items():
            env[k] = normalize_env_override_value(k, v)

    # Re-enforce clean spill disable invariants if NVME_SPILL_GIB=0
    if cfg.nvme_spill_gib == 0:
        for k in SPILL_DISABLE_CLEAR_KEYS:
            env.pop(k, None)
        env["TF_DS_SPILL_GIB"] = "0"

    return env


def _extra_weight_mounts(cfg: ClusterConfig) -> list[str]:
    mounts: list[str] = []
    if cfg.mode != "exl3":
        mounts.extend(
            [
                "-v",
                f"{cfg.tfq3_tables_dir}:/tfq3:ro",
                "-v",
                f"{cfg.tffpw_dir}:{cfg.tfpw_container_mount}:ro",
            ]
        )
    if cfg.litetree_path:
        mounts.extend(["-v", f"{cfg.litetree_path}:/litetree/litetree_dspark_v1.bin:ro"])
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        mounts.extend(["-v", f"{cfg.loop_adapter_dir}:/loop-adapter:ro"])
    return mounts


def list_container_mounts(cfg: ClusterConfig, *, node: str, api_key_host_path: str | None = None) -> list[str]:
    """Return human/JSON list of bind mount specs for Head (rank 0) or Worker (rank 1)."""
    mounts: list[str] = []
    if cfg.mode != "exl3":
        mounts.append(f"{cfg.tfq3_tables_dir}:/tfq3:ro")
        mounts.append(f"{cfg.tffpw_dir}:{cfg.tfpw_container_mount}:ro")
    if cfg.litetree_path:
        mounts.append(f"{cfg.litetree_path}:/litetree/litetree_dspark_v1.bin:ro")
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        mounts.append(f"{cfg.loop_adapter_dir}:/loop-adapter:ro")

    if node == "head":
        key_path = api_key_host_path or str(cfg.expanded_api_key_file())
        mounts.extend(
            [
                f"{cfg.r0_model_dir}:/model:ro",
                f"{cfg.r0_rank_cache_dir}:/rank-cache:ro",
                f"{cfg.r0_engram_dir}:/engram:ro",
                f"{cfg.r0_kit_dir}:/kit:ro",
                f"{key_path}:/run/secrets/tensorfold-api-key:ro",
            ]
        )
        if cfg.nvme_spill_gib > 0:
            mounts.append(f"{cfg.r0_spill_dir}:/spill:rw")
    else:
        mounts.extend(
            [
                f"{cfg.r1_model_dir}:/model:ro",
                f"{cfg.r1_rank_cache_dir}:/rank-cache:ro",
                f"{cfg.r1_engram_dir}:/engram:ro",
                f"{cfg.r1_kit_dir}:/kit:ro",
            ]
        )
        if cfg.nvme_spill_gib > 0:
            mounts.append(f"{cfg.r1_spill_dir}:/spill:rw")
    return mounts


def build_rank1_run_argv(
    cfg: ClusterConfig,
    runtime: ResolvedRuntime,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Build exact container run argv for Rank 1 (worker Spark)."""
    env = build_serving_env_map(cfg, repo_root=repo_root)
    argv = [
        runtime.executable,
        "run",
        "-d",
        "--name",
        cfg.container_name,
        *build_common_container_flags(cfg, runtime),
        *_extra_weight_mounts(cfg),
    ]
    for k in sorted(env):
        argv.extend(["-e", f"{k}={env[k]}"])
    argv.extend(
        [
            "-v",
            f"{cfg.r1_model_dir}:/model:ro",
            "-v",
            f"{cfg.r1_rank_cache_dir}:/rank-cache:ro",
            "-v",
            f"{cfg.r1_engram_dir}:/engram:ro",
            "-v",
            f"{cfg.r1_kit_dir}:/kit:ro",
        ]
    )
    if cfg.nvme_spill_gib > 0:
        argv.extend(["-v", f"{cfg.r1_spill_dir}:/spill:rw"])
    argv.extend(
        [
            cfg.image,
            "tf-dsv41-lanes",
            "/model",
            "/rank-cache",
            "1",
            "2",
            cfg.master_addr,
            str(cfg.master_port),
            "/kit",
            "--engram",
            "/engram",
            "--token-map",
            "/kit/dsv41_token_map.json",
            "--pool",
            str(cfg.kv_pool_tokens),
            "--streams",
            str(cfg.streams),
            "--drafts",
            "1",
            "--graphs",
            "1",
            "--side",
            "1",
            "--prefetch",
            "1",
            "--aio",
            "1",
            "--graph-cap",
            str(cfg.graph_cap),
            "--rdma",
            cfg.rdma_hcas,
        ]
    )
    if cfg.nvme_spill_gib > 0:
        argv.extend(["--spill-min-tokens", str(cfg.spill_min_tokens)])
        if cfg.spill_min_free_gib is not None:
            argv.extend(["--spill-min-free-gib", str(cfg.spill_min_free_gib)])
    return argv


def build_rank0_run_argv(
    cfg: ClusterConfig,
    runtime: ResolvedRuntime,
    *,
    api_key_host_path: str | None = None,
    repo_root: Path | None = None,
) -> list[str]:
    """Build exact container run argv for Rank 0 (head Spark)."""
    env = build_serving_env_map(cfg, repo_root=repo_root)
    env.update(
        {
            "TF_TP_WORLD": "2",
            "TF_TP_MASTER": cfg.master_addr,
            "TF_TP_PORT": str(cfg.master_port),
            "TF_DS_RANK_CACHE": "/rank-cache",
            "TF_DS_KIT": "/kit",
            "TF_DS_ENGRAM": "/engram",
            "TF_DS_TOKEN_MAP": "/kit/dsv41_token_map.json",
            "TF_DS_GRAPHS": "1",
            "TF_DS_GRAPH_CAP": str(cfg.graph_cap),
            "TF_DS_HC_SIDE": "1",
            "TF_DS_L2_PREFETCH": "1",
            "TF_DS_ENGRAM_AIO": "1",
            "TF_RDMA_DEVICES": cfg.rdma_hcas,
        }
    )
    key_path = api_key_host_path or str(cfg.expanded_api_key_file())
    argv = [
        runtime.executable,
        "run",
        "-d",
        "--name",
        cfg.container_name,
        *build_common_container_flags(cfg, runtime),
        *_extra_weight_mounts(cfg),
    ]
    for k in sorted(env):
        argv.extend(["-e", f"{k}={env[k]}"])
    argv.extend(
        [
            "-v",
            f"{cfg.r0_model_dir}:/model:ro",
            "-v",
            f"{cfg.r0_rank_cache_dir}:/rank-cache:ro",
            "-v",
            f"{cfg.r0_engram_dir}:/engram:ro",
            "-v",
            f"{cfg.r0_kit_dir}:/kit:ro",
            "-v",
            f"{key_path}:/run/secrets/tensorfold-api-key:ro",
        ]
    )
    if cfg.nvme_spill_gib > 0:
        argv.extend(["-v", f"{cfg.r0_spill_dir}:/spill:rw"])
    argv.extend(
        [
            cfg.image,
            "tensorfold-native",
            "serve",
            "/model",
            "--backend",
            "cuda",
            "--host",
            cfg.host,
            "--port",
            str(cfg.port),
            "--name",
            cfg.served_name,
            "--context",
            str(cfg.context_tokens),
            "--parallel",
            str(cfg.streams),
            "--max-tokens",
            str(cfg.max_tokens),
            "--temperature",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--thinking",
            "--api-key-file",
            "/run/secrets/tensorfold-api-key",
        ]
    )
    if cfg.nvme_spill_gib > 0:
        argv.extend(
            [
                "--spill-dir",
                "/spill",
                "--spill-gib",
                str(cfg.nvme_spill_gib),
                "--spill-min-tokens",
                str(cfg.spill_min_tokens),
            ]
        )
        if cfg.spill_min_free_gib is not None:
            argv.extend(["--spill-min-free-gib", str(cfg.spill_min_free_gib)])
    return argv


def build_stop_argv(cfg: ClusterConfig, runtime: ResolvedRuntime) -> list[str]:
    """Build container teardown command."""
    return [runtime.executable, "rm", "-f", cfg.container_name]


def build_posix_stop_script(stop_argv: list[str]) -> str:
    """Build a POSIX /bin/sh stop script that tolerates missing containers but propagates real errors."""
    cmd = posix_join(stop_argv)
    return (
        "set -u\n"
        f"out=$({cmd} </dev/null 2>&1)\n"
        "rc=$?\n"
        "if [ \"$rc\" -eq 0 ]; then\n"
        "  [ -n \"$out\" ] && printf '%s\\n' \"$out\"\n"
        "  exit 0\n"
        "fi\n"
        "case \"$out\" in\n"
        "  *[Nn]o\\ such\\ container*|*[Nn]o\\ container\\ with\\ name\\ or\\ ID*|*[Cc]ontainer\\ not\\ found*|*[Nn]o\\ containers\\ found*)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n"
        "printf '%s\\n' \"$out\" >&2\n"
        "exit \"$rc\"\n"
    )


def is_container_not_found(res: CommandResult) -> bool:
    """Return True if a non-zero container `rm` failure indicates only that the container does not exist."""
    if res.returncode == 0:
        return False
    if res.returncode == 127:
        return False
    text = f"{res.stderr}\n{res.stdout}".lower()
    if any(bad in text for bad in ("command not found", "permission denied", "cannot connect", "connection refused")):
        return False
    return any(
        marker in text
        for marker in (
            "no such container",
            "no container with name or id",
            "container not found",
            "no containers found",
        )
    )


def evaluate_stop_results(
    local_res: CommandResult | None,
    remote_res: CommandResult | None,
    *,
    worker: str = "",
    skip_worker: bool = False,
) -> tuple[bool, list[str]]:
    """Evaluate local and remote stop results, tolerating missing containers but surfacing real errors."""
    errors: list[str] = []
    if local_res is not None and local_res.returncode != 0 and not is_container_not_found(local_res):
        detail = (local_res.stderr or local_res.stdout or f"exit code {local_res.returncode}").strip()
        errors.append(f"head container stop failed: {detail}")
    if not skip_worker and remote_res is not None and remote_res.returncode != 0 and not is_container_not_found(remote_res):
        detail = (remote_res.stderr or remote_res.stdout or f"exit code {remote_res.returncode}").strip()
        target = f" ({worker})" if worker else ""
        errors.append(f"worker{target} container stop failed: {detail}")
    return len(errors) == 0, errors


def build_image_inspect_argv(runtime: ResolvedRuntime, image: str) -> list[str]:
    """Build container image inspect argv."""
    return [runtime.executable, "image", "inspect", image]


def check_image_present_local(
    runtime: ResolvedRuntime,
    image: str,
    runner: CommandRunner,
    *,
    timeout: float = 15.0,
) -> ImageCheckResult:
    """Check whether ``image`` exists in the local container image store."""
    res = runner.run(build_image_inspect_argv(runtime, image), timeout=timeout)
    if res.returncode == 0:
        return ImageCheckResult(node="head", image=image, present=True, detail="present")
    if res.returncode == 127:
        return ImageCheckResult(
            node="head",
            image=image,
            present=False,
            runtime_ok=False,
            detail=(res.stderr or f"{runtime.executable} not found").strip(),
        )
    return ImageCheckResult(
        node="head",
        image=image,
        present=False,
        detail=(res.stderr or res.stdout or f"image inspect exited {res.returncode}").strip(),
    )


def check_image_present_remote(
    runtime: ResolvedRuntime,
    worker: str,
    image: str,
    runner: CommandRunner,
    *,
    worker_runtime_cmd: str | None = None,
    timeout: float = 20.0,
) -> ImageCheckResult:
    """Check whether ``image`` exists in the Worker container image store over shell-agnostic SSH."""
    rt_cmd = (worker_runtime_cmd or runtime.executable).strip()
    script = (
        "set -u\n"
        f"RT={posix_quote(rt_cmd)}\n"
        "if ! command -v \"$RT\" >/dev/null 2>&1; then\n"
        "  echo \"IMAGE_STATE=no_runtime\"\n"
        "  exit 0\n"
        "fi\n"
        f"if \"$RT\" image inspect {posix_quote(image)} >/dev/null 2>&1; then\n"
        "  echo \"IMAGE_STATE=present\"\n"
        "else\n"
        "  echo \"IMAGE_STATE=missing\"\n"
        "fi\n"
    )
    res = run_remote_posix(runner, worker, script, timeout=timeout)
    if res.returncode != 0:
        return ImageCheckResult(
            node="worker",
            image=image,
            present=False,
            ssh_ok=False,
            detail=(res.stderr or res.stdout or f"ssh exited {res.returncode}").strip(),
        )
    out = res.stdout.strip()
    if "IMAGE_STATE=no_runtime" in out:
        return ImageCheckResult(
            node="worker",
            image=image,
            present=False,
            runtime_ok=False,
            detail=f"container runtime '{rt_cmd}' not found on {worker}",
        )
    if "IMAGE_STATE=missing" in out:
        return ImageCheckResult(
            node="worker",
            image=image,
            present=False,
            detail=f"image '{image}' not found on {worker}",
        )
    return ImageCheckResult(node="worker", image=image, present=True, detail="present")


def build_image_transfer_spec(
    runtime: ResolvedRuntime,
    *,
    image_tag: str,
    worker: str,
    worker_runtime_cmd: str | None = None,
    connect_timeout: int = 10,
) -> ImageTransferSpec:
    """Build shell-agnostic Head->Worker streaming image transfer pipeline spec."""
    save_argv = (runtime.executable, "save", image_tag)
    remote_cmd = (worker_runtime_cmd or runtime.executable).strip()
    load_ssh_argv = tuple(build_ssh_raw_argv(worker, [remote_cmd, "load"], connect_timeout=connect_timeout))
    pipeline_display = f"{posix_join(save_argv)} | {posix_join(load_ssh_argv)}"
    return ImageTransferSpec(
        image_tag=image_tag,
        worker=worker,
        save_argv=save_argv,
        load_ssh_argv=load_ssh_argv,
        pipeline_display=pipeline_display,
    )


def transfer_image_to_worker(
    spec: ImageTransferSpec,
    runner: CommandRunner,
    *,
    timeout: float = 3600.0,
) -> CommandResult:
    """Stream container image archive from Head directly into Worker runtime load over SSH."""
    return run_stream_pipeline(runner, spec.save_argv, spec.load_ssh_argv, timeout=timeout)


def fetch_container_logs(
    cfg: ClusterConfig,
    runtime: ResolvedRuntime,
    runner: CommandRunner,
    *,
    tail: int = 40,
    include_head: bool = True,
    include_worker: bool = True,
) -> dict[str, str]:
    """Best-effort fetch of recent Head and/or Worker container logs for failure diagnostics."""
    logs: dict[str, str] = {}
    logs_argv = [runtime.executable, "logs", "--tail", str(tail), cfg.container_name]
    if include_head:
        res = runner.run(logs_argv, timeout=10.0)
        text = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
        if text:
            logs["head"] = text
    if include_worker and cfg.worker:
        w_res = run_remote_posix(
            runner,
            cfg.worker,
            build_posix_exec_script(logs_argv, ignore_errors=True),
            timeout=12.0,
        )
        text = (w_res.stdout + ("\n" + w_res.stderr if w_res.stderr else "")).strip()
        if text:
            logs["worker"] = text
    return logs


def build_rank_cache_argv(
    runtime: ResolvedRuntime,
    *,
    image: str,
    model_dir: str,
    out_dir: str,
    rank: int,
    world: int = 2,
) -> list[str]:
    """Build offline rank-cache builder command (Podman-default, Docker-optional)."""
    if rank not in (0, 1):
        raise ValueError(f"rank must be 0 or 1, got {rank}")
    argv = [runtime.executable, "run", "--rm", "--network", "none"]
    if runtime.flavor == "podman":
        argv.extend(["--security-opt", "label=disable"])
    argv.extend(
        [
            "-v",
            f"{model_dir}:/model:ro",
            "-v",
            f"{out_dir}:/out:rw",
            "--entrypoint",
            "tf-dsv41-rank-cache",
            image,
            "/model",
            "/out",
            str(rank),
            str(world),
        ]
    )
    return argv


def build_engine_image_argv(
    runtime: ResolvedRuntime,
    *,
    containerfile: Path,
    context_dir: Path,
    image_tag: str,
    fork_url: str,
    fork_tag: str,
) -> list[str]:
    """Build Podman-default / Docker-optional container image build argv pinned to TensorFold fork tag."""
    return [
        runtime.executable,
        "build",
        "-f",
        str(containerfile),
        "-t",
        image_tag,
        "--build-arg",
        f"TENSORFOLD_FORK_URL={fork_url}",
        "--build-arg",
        f"TENSORFOLD_FORK_TAG={fork_tag}",
        str(context_dir),
    ]


def stop_cluster(
    cfg: ClusterConfig,
    runtime: ResolvedRuntime,
    runner: CommandRunner,
    *,
    dry_run: bool = False,
    skip_head: bool = False,
    skip_worker: bool = False,
) -> tuple[CommandResult | None, CommandResult | None, list[str], str]:
    """Stop containers on head and worker using shell-agnostic SSH."""
    stop_argv = build_stop_argv(cfg, runtime)
    remote_script = build_posix_stop_script(stop_argv)
    if dry_run:
        return None, None, stop_argv, remote_script
    local_res: CommandResult | None = None
    if not skip_head:
        local_res = runner.run(stop_argv, timeout=30.0)
    remote_res: CommandResult | None = None
    if not skip_worker:
        remote_res = run_remote_posix(runner, cfg.worker, remote_script, timeout=30.0)
    return local_res, remote_res, stop_argv, remote_script
