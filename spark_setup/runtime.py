"""Podman-default + Docker-optional container command builders and lifecycle helpers."""
from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import ClusterConfig, parse_env_file
from .ssh import CommandResult, CommandRunner, build_posix_exec_script, run_remote_posix


@dataclass(frozen=True)
class ResolvedRuntime:
    """Resolved container runtime flavor ('podman' or 'docker') and executable."""

    flavor: str  # "podman" | "docker"
    executable: str


def resolve_runtime(
    requested: str = "podman",
    *,
    explicit_cmd: str = "",
    which_fn: Callable[[str], str | None] = shutil.which,
) -> ResolvedRuntime:
    """Resolve runtime with Podman as default and Docker as first-class optional."""
    req = requested.strip().lower()
    if req not in ("podman", "docker", "auto"):
        raise ValueError(f"Unsupported container runtime {requested!r}; expected podman, docker, or auto.")
    if explicit_cmd:
        flavor = req if req in ("podman", "docker") else ("docker" if "docker" in Path(explicit_cmd).name.lower() else "podman")
        return ResolvedRuntime(flavor=flavor, executable=explicit_cmd)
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


def build_serving_env_map(
    cfg: ClusterConfig,
    *,
    repo_root: Path | None = None,
) -> dict[str, str]:
    """Merge base env profile + verified v1214-spark-rc2.9 serving overrides."""
    env: dict[str, str] = {}

    # 1. Load checked-in env profile if available (for Direct-FP8 modes)
    if cfg.mode != "exl3" and repo_root is not None and cfg.env_profile:
        prof_path = Path(cfg.env_profile)
        if not prof_path.is_absolute():
            prof_path = repo_root / prof_path
        if prof_path.is_file():
            env.update(parse_env_file(prof_path))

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
        env["TF_DS_EXPERT_TOPP"] = f"{cfg.moe_top_p:.4f}".rstrip("0").rstrip(".")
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
    else:
        env.pop("TF_DS_SPILL_DIR", None)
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
                "TF_DS_TREE_MAX_STREAMS": str(cfg.streams),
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

    # 8. Optional spark-attic (GB10 display carveout)
    if cfg.enable_carveout:
        env["TF_CUDA_CARVEOUT"] = "1"
        env["TF_CUDA_CARVEOUT_MIB"] = str(cfg.carveout_mib)
        env["TF_DRM_CARD"] = cfg.drm_card
    else:
        env.pop("TF_CUDA_CARVEOUT", None)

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
    return argv


def build_stop_argv(cfg: ClusterConfig, runtime: ResolvedRuntime) -> list[str]:
    """Build container teardown command."""
    return [runtime.executable, "rm", "-f", cfg.container_name]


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
) -> tuple[CommandResult | None, CommandResult | None, list[str], str]:
    """Stop containers on head and worker using shell-agnostic SSH."""
    stop_argv = build_stop_argv(cfg, runtime)
    remote_script = build_posix_exec_script(stop_argv, ignore_errors=True)
    if dry_run:
        return None, None, stop_argv, remote_script
    local_res = runner.run(stop_argv, timeout=30.0)
    remote_res = run_remote_posix(runner, cfg.worker, remote_script, timeout=30.0)
    return local_res, remote_res, stop_argv, remote_script
