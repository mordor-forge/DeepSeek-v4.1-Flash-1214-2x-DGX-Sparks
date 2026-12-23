"""Deep deployment planning module for `spark-setup plan` (human & `--json`).

Consolidates the Certified Environment & Release Manifest, resolved container
runtime, ENV_PROFILE diff + config overrides, weight/Engram staging & sync plan,
Head->Worker engine image transfer pipeline, serving mounts, parameter tradeoffs,
and UMA/NVMe/RoCE resource budgets behind a small deterministic interface.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import ClusterConfig
from .defaults import (
    ENGINE_DEFAULT_SPILL_MIN_FREE_GIB,
    ENGRAM_FOOTPRINT_GIB,
    SPILL_DISABLE_CLEAR_KEYS,
    STORAGE_HEADROOM_GIB,
    WEIGHTS_FOOTPRINT_GIB,
)
from .manifest import CertifiedEnvironmentManifest, load_manifest
from .runtime import (
    ResolvedRuntime,
    build_engine_image_argv,
    build_image_transfer_spec,
    build_posix_stop_script,
    build_rank0_run_argv,
    build_rank1_run_argv,
    build_serving_env_map,
    build_stop_argv,
    format_http_url,
    list_container_mounts,
    load_env_profile_map,
    resolve_runtime,
)
from .ssh import build_posix_exec_script, posix_join
from .wizard import build_download_plan

PLAN_SCHEMA_VERSION = "1.0"


def _current_tradeoff_value(cfg: ClusterConfig, key: str) -> Any:
    if key == "prefill_interleave":
        return f"{cfg.prefill_interleave_chunk} / {cfg.prefill_interleave_ms}"
    if key == "tf_ds_rep_guard":
        if cfg.tf_ds_rep_guard:
            return f"1 ({cfg.tf_ds_rep_guard_min_tokens} tok / {cfg.tf_ds_rep_guard_min_reps} reps)"
        return "0 (OFF)"
    if key == "experimental_looping":
        if cfg.experimental_looping and cfg.loop_depth >= 2:
            return f"ON (mode={cfg.loop_mode}, D={cfg.loop_depth})"
        return "OFF (D=1)"
    if key == "gpu_clock_cap":
        return "host-level (sudo nvidia-smi -lgc 0,2200)"
    if hasattr(cfg, key):
        return getattr(cfg, key)
    return None


def _compute_env_diff(profile_env: Mapping[str, str], effective_env: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Return keys where effective serving env overrides or removes ENV_PROFILE defaults."""
    diff: dict[str, dict[str, Any]] = {}
    for k in sorted(set(profile_env) | set(effective_env)):
        p_val = profile_env.get(k)
        e_val = effective_env.get(k)
        if p_val != e_val:
            if p_val is not None and e_val is None:
                diff[k] = {"profile": p_val, "effective": None, "action": "unset"}
            elif p_val is not None and e_val is not None:
                diff[k] = {"profile": p_val, "effective": e_val, "action": "override"}
    return diff


def build_deployment_plan(
    cfg: ClusterConfig,
    *,
    repo_root: Path | None = None,
    manifest: CertifiedEnvironmentManifest | None = None,
    runtime: ResolvedRuntime | None = None,
    containerfile: Path | None = None,
    local_only: bool = False,
) -> dict[str, Any]:
    """Build a complete, strictly read-only deployment plan for humans and coding agents."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    active_manifest = manifest if manifest is not None else load_manifest(repo_root=root)
    rt = runtime if runtime is not None else resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)

    cf_path = containerfile if containerfile is not None else (root / active_manifest.engine.get("containerfile", "engine/Containerfile"))
    prof_path, profile_env = load_env_profile_map(cfg, repo_root=root)
    effective_env = build_serving_env_map(cfg, repo_root=root)
    env_diff = _compute_env_diff(profile_env, effective_env)

    dl_plan = build_download_plan(cfg, manifest=active_manifest)
    build_argv = build_engine_image_argv(
        rt,
        containerfile=cf_path,
        context_dir=cf_path.parent,
        image_tag=cfg.image,
        fork_url=cfg.tensorfold_fork_url,
        fork_tag=cfg.tensorfold_fork_tag,
    )
    transfer_spec = (
        build_image_transfer_spec(rt, image_tag=cfg.image, worker=cfg.worker)
        if (not local_only and cfg.worker)
        else None
    )

    r0_argv = build_rank0_run_argv(cfg, rt, repo_root=root)
    r1_argv = build_rank1_run_argv(cfg, rt, repo_root=root)
    r1_script = build_posix_exec_script(r1_argv)
    stop_argv = build_stop_argv(cfg, rt)
    stop_worker_script = build_posix_stop_script(stop_argv)

    budgets = active_manifest.storage_budgets_gib
    required_per_node = round(
        WEIGHTS_FOOTPRINT_GIB + ENGRAM_FOOTPRINT_GIB + float(cfg.nvme_spill_gib) + STORAGE_HEADROOM_GIB,
        1,
    )
    effective_min_free = (
        cfg.spill_min_free_gib if cfg.spill_min_free_gib is not None else ENGINE_DEFAULT_SPILL_MIN_FREE_GIB
    )
    upfront_with_image = round(
        float(budgets.get("weights_per_node", WEIGHTS_FOOTPRINT_GIB))
        + float(budgets.get("engram_per_node", ENGRAM_FOOTPRINT_GIB))
        + float(cfg.nvme_spill_gib)
        + float(budgets.get("container_image", 15.0)),
        2,
    )
    head_peak_incl_image = round(
        upfront_with_image + float(budgets.get("head_temp_rank1_download", 88.28)),
        2,
    )
    upfront_to_fill_spill = (
        round(upfront_with_image + float(effective_min_free), 2) if cfg.nvme_spill_gib > 0 else upfront_with_image
    )

    tradeoffs_annotated = [
        {
            **t.to_dict(),
            "current_value": _current_tradeoff_value(cfg, t.key),
        }
        for t in active_manifest.parameter_tradeoffs
    ]

    model_info = active_manifest.model
    cert_hw = active_manifest.certified_environment.get("hardware", {})
    cert_net = active_manifest.certified_environment.get("network", {})
    min_req = active_manifest.minimum_requirements

    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "release_id": active_manifest.release_id,
        "certified_date": active_manifest.certified_date,
        "manifest_source": active_manifest.source_path,
        "cluster": {
            "master_addr": cfg.master_addr,
            "worker": cfg.worker,
            "worker_addr": cfg.worker_addr,
            "ssh_user": cfg.ssh_user,
            "master_port": cfg.master_port,
            "socket_ifname": cfg.socket_ifname,
            "rdma_hcas": cfg.rdma_hca_list,
            "rdma_gid_index": cfg.rdma_gid_index,
            "host": cfg.host,
            "port": cfg.port,
            "endpoint": format_http_url(cfg.host, cfg.port, "/v1"),
            "health_url": format_http_url(cfg.host, cfg.port, "/health", for_local_probe=True),
            "served_name": cfg.served_name,
            "api_auth_required": True,
            "api_key_file": cfg.api_key_file,
        },
        "engine": {
            "name": active_manifest.engine.get("name", "TensorFold"),
            "fork_url": cfg.tensorfold_fork_url,
            "fork_tag": cfg.tensorfold_fork_tag,
            "fork_commit": active_manifest.engine.get("fork_commit"),
            "image_tag": cfg.image,
            "containerfile": str(cf_path),
            "env_profile": cfg.env_profile,
            "env_profile_resolved": str(prof_path) if prof_path is not None else None,
            "target_sm": active_manifest.engine.get("target_sm", "sm_121"),
            "audited_fatbins_total": active_manifest.engine.get(
                "audited_fatbins_total", len(active_manifest.audited_fatbins)
            ),
            "containerfile_env_mapped_fatbins": active_manifest.engine.get(
                "containerfile_env_mapped_fatbins",
                sum(1 for f in active_manifest.audited_fatbins if f.env_var),
            ),
            "audited_fatbins": [f.to_dict() for f in active_manifest.audited_fatbins],
        },
        "runtime": {
            "requested": cfg.container_runtime,
            "flavor": rt.flavor,
            "executable": rt.executable,
            "cdi_gpu_device": cfg.cdi_gpu_device if rt.flavor == "podman" else None,
            "podman_security_opt": cfg.podman_security_opt if rt.flavor == "podman" else None,
            "container_name": cfg.container_name,
        },
        "weights": {
            "weight_profile": cfg.weight_profile,
            "mode": cfg.mode,
            "hf_weights_repo": cfg.hf_weights_repo,
            "total_pack_files": dl_plan["hf_pack_total_files"],
            "hashed_payload_files": dl_plan["hf_pack_hashed_files"],
            "checksum_file": active_manifest.weights.get("checksum_file", "SHA256SUMS.txt"),
            "engram_repo": cfg.engram_repo,
            "engram_required_files": list(active_manifest.weights.get("engram_required_files", [])),
            "optional_adapters": dict(active_manifest.weights.get("optional_adapters", {})),
            "weights_pack_dir": dl_plan["weights_pack_dir"],
        },
        "mounts": {
            "head": list_container_mounts(cfg, node="head"),
            "worker": list_container_mounts(cfg, node="worker"),
        },
        "environment": {
            "env_profile": cfg.env_profile,
            "profile_var_count": len(profile_env),
            "effective_var_count": len(effective_env),
            "config_overrides": env_diff,
            "explicit_env_overrides": dict(cfg.env_overrides),
            "spill_disabled_cleared_keys": list(SPILL_DISABLE_CLEAR_KEYS) if cfg.nvme_spill_gib == 0 else [],
        },
        "parameter_tradeoffs": tradeoffs_annotated,
        "resource_budgets": {
            "uma": {
                "physical_gib_per_node": cert_hw.get("physical_uma_gib", 128.0),
                "linux_mem_total_gib": cert_hw.get("linux_mem_total_gib", 121.69),
                "resident_weights_gib_per_node": model_info.get("resident_weights_gib_per_node", 84.5),
                "resident_weights_gib_cluster": model_info.get("resident_weights_gib_cluster", 169.0),
                "per_rank_resident_params_billions": model_info.get("per_rank_resident_params_billions", 276),
                "total_resident_params_billions": model_info.get("total_resident_params_billions", 552),
                "effective_bpw": model_info.get("effective_bpw", 2.63),
                "direct_fp8_moe_bpw": model_info.get("direct_fp8_moe_bpw", 2.566),
                "context_tokens": cfg.context_tokens,
                "kv_pool_tokens": cfg.kv_pool_tokens,
                "prompt_cache_gib": cfg.prompt_cache_gib,
            },
            "nvme_gib": {
                "weights_per_node": float(budgets.get("weights_per_node", WEIGHTS_FOOTPRINT_GIB)),
                "engram_per_node": float(budgets.get("engram_per_node", ENGRAM_FOOTPRINT_GIB)),
                "configured_spill_per_node": float(cfg.nvme_spill_gib),
                "spill_min_free_gib": cfg.spill_min_free_gib,
                "effective_spill_min_free_gib": effective_min_free if cfg.nvme_spill_gib > 0 else 0,
                "spill_min_free_4tb_recommended": float(budgets.get("spill_min_free_4tb_recommended", 100.0)),
                "container_image": float(budgets.get("container_image", 15.0)),
                "required_per_node_excl_image": required_per_node,
                "upfront_per_node_with_image": upfront_with_image,
                "upfront_per_node_to_fill_spill": upfront_to_fill_spill,
                "head_peak_incl_image": head_peak_incl_image,
                "headroom_min": STORAGE_HEADROOM_GIB,
                "storage_math_note": active_manifest.storage_math_note,
            },
            "network": {
                "interconnect": cert_net.get("interconnect", "Dual-rail 200 GbE ConnectX-7 RoCEv2"),
                "configured_rails": len(cfg.rdma_hca_list),
                "certified_rails": int(cert_net.get("active_rails", 2)),
                "rdma_hcas": cfg.rdma_hca_list,
                "socket_ifname": cfg.socket_ifname,
                "rdma_gid_index": cfg.rdma_gid_index,
                "min_recommended_mtu": int(min_req.get("mtu_min_recommended", 4096)),
                "certified_mtu": int(cert_net.get("mtu", 4200)),
            },
        },
        "commands": {
            "download_quantized_pack": dl_plan["commands"]["download_quantized_pack"],
            "verify_checksums": dl_plan["commands"]["verify_checksums"],
            "download_official_engram": dl_plan["commands"]["download_official_engram"],
            "wire_directories": dl_plan["commands"]["wire_directories"],
            "prepare_worker_dirs": dl_plan["commands"]["prepare_worker_dirs"],
            "rank1_sync": [item["rsync_command"] for item in dl_plan["rank1_sync"]],
            "verify_rank1_checksums": dl_plan["commands"]["verify_rank1_checksums"],
            "build_engine": posix_join(build_argv),
            "push_worker_image": transfer_spec.pipeline_display if transfer_spec is not None else None,
            "start_worker_posix": r1_script.rstrip(),
            "start_head": posix_join(r0_argv),
            "stop_head": posix_join(stop_argv),
            "stop_worker_posix": stop_worker_script.rstrip(),
        },
        "certified_baseline": active_manifest.baseline_summary(),
    }


def format_deployment_plan(plan: Mapping[str, Any]) -> str:
    """Format a deployment plan as crisp, readable terminal output for human operators."""
    eng = plan["engine"]
    rt = plan["runtime"]
    wt = plan["weights"]
    cl = plan["cluster"]
    env = plan["environment"]
    rb = plan["resource_budgets"]
    uma = rb["uma"]
    nvme = rb["nvme_gib"]
    net = rb["network"]
    cmds = plan["commands"]
    base = plan["certified_baseline"]
    base_os = base.get("os", {})
    base_gpu = base.get("gpu_stack", {})
    base_ct = base.get("container_stack", {})

    lines = [
        f"spark-setup plan (release={plan['release_id']}, runtime={rt['flavor']}, profile={wt['weight_profile']})",
        "=" * 78,
        "",
        "[1] Engine & Release Spec",
        f"  Fork      : {eng['fork_url']} @ {eng['fork_tag']}",
        f"  Image     : {eng['image_tag']} (Containerfile: {eng['containerfile']})",
        f"  Fatbins   : {eng['audited_fatbins_total']} audited sm_121 ({eng['containerfile_env_mapped_fatbins']} Containerfile env-mapped)",
        f"  Env Prof  : {eng['env_profile']} ({env['profile_var_count']} profile vars -> {env['effective_var_count']} effective)",
        "",
        "[2] Weights & External Engram",
        f"  HF Pack   : {wt['hf_weights_repo']} ({wt['total_pack_files']} files / {wt['hashed_payload_files']} hashed in {wt['checksum_file']})",
        f"  Engram    : {wt['engram_repo']} ({', '.join(wt['engram_required_files'])})",
        f"  Stage Dir : {wt['weights_pack_dir']}",
        "",
        "[3] Runtime, Cluster & Mounts",
        f"  Runtime   : flavor={rt['flavor']}, cmd={rt['executable']}, container={rt['container_name']}",
        f"  Cluster   : head={cl['master_addr']}, worker={cl['worker']}, iface={cl['socket_ifname']}, hcas={','.join(cl['rdma_hcas'])}, GID={cl['rdma_gid_index']}",
        f"  Endpoint  : {cl['endpoint']} (model={cl['served_name']}; Bearer API key required from {cl['api_key_file']})",
        "  Head Mounts:",
        *[f"    - {m}" for m in plan["mounts"]["head"]],
        "  Worker Mounts:",
        *[f"    - {m}" for m in plan["mounts"]["worker"]],
        "",
        "[4] Active Env Overrides vs ENV_PROFILE",
    ]
    overrides = env["config_overrides"]
    if overrides:
        for k, entry in overrides.items():
            if entry["action"] == "unset":
                lines.append(f"  - {k}: {entry['profile']} -> <unset>")
            else:
                lines.append(f"  - {k}: {entry['profile']} -> {entry['effective']}")
    else:
        lines.append("  (none; matches ENV_PROFILE defaults)")
    if env["explicit_env_overrides"]:
        lines.append("  Explicit config.env overrides:")
        for k in sorted(env["explicit_env_overrides"]):
            lines.append(f"    * {k}={env['explicit_env_overrides'][k]}")

    lines.extend(["", "[5] Serving Defaults & Tradeoff Notes"])
    for t in plan["parameter_tradeoffs"]:
        lines.append(f"  - {t['key']} (current={t['current_value']}, default={t['default']}, range={t['recommended_range']})")
        lines.append(f"      tradeoff : {t['tradeoff']}")
        lines.append(f"      change if: {t['when_to_change']}")

    lines.extend(
        [
            "",
            "[6] Resource Budgets",
            (
                f"  UMA/Node  : {uma['physical_gib_per_node']:.0f} GiB physical (~{uma['linux_mem_total_gib']} GiB Linux), "
                f"~{uma['resident_weights_gib_per_node']} GiB/Spark resident (~{uma['resident_weights_gib_cluster']} GiB cluster / "
                f"~{uma['total_resident_params_billions']}B total / ~{uma['per_rank_resident_params_billions']}B per rank @ ~{uma['effective_bpw']} bpw)"
            ),
            (
                f"  KV/Cache  : ctx={uma['context_tokens']:,}, kv_pool={uma['kv_pool_tokens']:,}, "
                f"ram_cache={uma['prompt_cache_gib']} GiB"
            ),
            (
                f"  NVMe/Node : ~{nvme['weights_per_node']:.0f} GiB weights + ~{nvme['engram_per_node']:.2f} GiB Engram + "
                f"{nvme['configured_spill_per_node']:.0f} GiB spill (min-free floor={nvme['effective_spill_min_free_gib']} GiB) + "
                f"~{nvme['container_image']:.0f} GiB image -> {nvme['upfront_per_node_with_image']:.2f} GiB/node "
                f"({nvme['upfront_per_node_to_fill_spill']:.2f} GiB to fill spill above floor; "
                f"Head peak {nvme['head_peak_incl_image']:.2f} GiB incl. temp Rank-1 download)"
            ),
            (
                f"  Network   : {net['interconnect']} (configured={net['configured_rails']} rail(s), "
                f"certified={net['certified_rails']}, MTU min={net['min_recommended_mtu']}/cert={net['certified_mtu']}, "
                f"GID={net['rdma_gid_index']})"
            ),
            "",
            "[7] Planned Lifecycle Commands (dry-run; nothing executed)",
            "  Build Engine (Head):",
            f"    {cmds['build_engine']}",
        ]
    )
    if cmds.get("push_worker_image"):
        lines.extend(
            [
                "  Stream Image to Worker (Head -> Worker):",
                f"    {cmds['push_worker_image']}",
            ]
        )
    lines.extend(
        [
            "  Download & Verify Weights (bash/zsh/fish):",
            f"    {cmds['download_quantized_pack']}",
            f"    {cmds['verify_checksums']}",
            f"    {cmds['download_official_engram']}",
            "  Worker Sync:",
            f"    {cmds['prepare_worker_dirs']}",
            *[f"    {c}" for c in cmds["rank1_sync"]],
            "  Launch & Teardown:",
            "    ./scripts/spark-setup start --dry-run",
            "    ./scripts/spark-setup stop --dry-run",
            "",
            "[8] Certified Reference Environment (non-sensitive)",
            (
                f"  OS/Kernel : {base_os.get('distro_pretty', '?')} / DGX OS {base_os.get('dgx_os_version', '?')} / "
                f"{base_os.get('kernel', '?')}"
            ),
            (
                f"  GPU Stack : NVIDIA driver {base_gpu.get('driver_version', '?')}, CUDA {base_gpu.get('cuda_version', '?')}, "
                f"clock cap {base_gpu.get('recommended_clock_cap_mhz', 2200)} MHz (`{base_gpu.get('clock_lock_command', '')}`)"
            ),
            (
                f"  Runtime   : {base_ct.get('primary_runtime', 'podman')} {base_ct.get('podman_version', '?')} "
                f"(CDI <= {base_ct.get('podman_49_max_cdi_version', '0.6.0')} on 4.9.x; optional docker {base_ct.get('optional_docker_version', '?')})"
            ),
        ]
    )
    return "\n".join(lines)


def format_deployment_plan_json(plan: Mapping[str, Any]) -> str:
    return json.dumps(plan, indent=2)
