"""Interactive & non-interactive setup wizard, HuggingFace staging plan, and optional fetch runner."""
from __future__ import annotations

import getpass
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from .config import ClusterConfig
from .defaults import (
    DEFAULT_OFFICIAL_ENGRAM_REPO,
    DENSE_OVERLAY_VISION_SHARD,
    ENGINE_DEFAULT_SPILL_MIN_FREE_GIB,
    EXIT_FAIL,
    EXIT_OK,
    HF_OPTIONAL_ADAPTER_SUBDIR,
    HF_OPTIONAL_LITETREE_FILE,
    HF_PACK_HASHED_FILES,
    HF_PACK_TOTAL_FILES,
    HF_PACKAGE_SUBDIRS,
    MAX_LEGACY_POSIX_SPILL_GIB,
    OFFICIAL_ENGRAM_SHARDS,
    RANK0_CACHE_GLOB,
    RANK1_CACHE_GLOB,
    RECOMMENDED_SPILL_MIN_FREE_GIB,
    VALID_LOOP_DEPTHS,
    VALID_RUNTIMES,
    WEIGHT_PROFILES,
)
from .manifest import CertifiedEnvironmentManifest, load_manifest
from .runtime import format_http_url
from .ssh import (
    CommandRunner,
    build_posix_exec_script,
    build_ssh_argv,
    build_ssh_raw_argv,
    posix_join,
    posix_quote,
)


def _prompt_text(
    label: str,
    default: str,
    *,
    input_fn: Callable[[str], str],
    out: TextIO,
    validator: Callable[[str], str | None] | None = None,
) -> str:
    while True:
        prompt = f"{label} [{default}]: " if default else f"{label}: "
        raw = input_fn(prompt).strip()
        val = raw if raw else default
        if validator is None:
            return val
        err = validator(val)
        if err is None:
            return val
        out.write(f"  ! {err}\n")


def _prompt_choice(
    label: str,
    choices: tuple[str, ...],
    default: str,
    *,
    input_fn: Callable[[str], str],
    out: TextIO,
) -> str:
    opts = "/".join(choices)

    def _val(v: str) -> str | None:
        if v not in choices:
            return f"Choose one of: {', '.join(choices)}"
        return None

    return _prompt_text(f"{label} ({opts})", default, input_fn=input_fn, out=out, validator=_val)


def _prompt_int(
    label: str,
    default: int,
    *,
    min_val: int,
    max_val: int | None = None,
    input_fn: Callable[[str], str],
    out: TextIO,
) -> int:
    def _val(v: str) -> str | None:
        try:
            n = int(v)
        except ValueError:
            return "Enter a whole number."
        if n < min_val:
            return f"Must be >= {min_val}."
        if max_val is not None and n > max_val:
            return f"Must be <= {max_val}."
        return None

    return int(_prompt_text(label, str(default), input_fn=input_fn, out=out, validator=_val))


def _prompt_optional_int(
    label: str,
    default: int | None,
    *,
    min_val: int,
    max_val: int | None = None,
    input_fn: Callable[[str], str],
    out: TextIO,
) -> int | None:
    default_str = "" if default is None else str(default)
    while True:
        hint = f" [{default_str}]" if default_str else " [unset]"
        raw = input_fn(f"{label}{hint}: ").strip()
        if not raw:
            return default
        if raw.lower() in ("none", "unset", "default"):
            return None
        try:
            n = int(raw)
        except ValueError:
            out.write("  ! Enter a whole number (or 'unset').\n")
            continue
        if n < min_val:
            out.write(f"  ! Must be >= {min_val}.\n")
            continue
        if max_val is not None and n > max_val:
            out.write(f"  ! Must be <= {max_val}.\n")
            continue
        return n


def _prompt_yes_no(
    label: str,
    default: bool,
    *,
    input_fn: Callable[[str], str],
    out: TextIO,
) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input_fn(f"{label} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        out.write("  ! Please enter y or n.\n")


def _try_load_manifest(manifest: CertifiedEnvironmentManifest | None = None) -> CertifiedEnvironmentManifest | None:
    if manifest is not None:
        return manifest
    try:
        return load_manifest()
    except (FileNotFoundError, ValueError, OSError):
        return None


def _write_tradeoff_hint(out: TextIO, manifest: CertifiedEnvironmentManifest | None, key: str) -> None:
    if manifest is None:
        return
    t = manifest.tradeoff_for(key)
    if t is not None:
        out.write(f"  tip ({t.key}): {t.tradeoff}\n")


def detect_smart_defaults(
    base: ClusterConfig | None = None,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> ClusterConfig:
    """Create a starting ClusterConfig seeded with local user & runtime detection."""
    cfg = base if base is not None else ClusterConfig()
    try:
        user = getpass.getuser()
        if user and cfg.ssh_user == "ubuntu":
            cfg.ssh_user = user
    except (OSError, KeyError, ImportError):
        user = ""
    if cfg.container_runtime == "auto":
        cfg.container_runtime = "podman" if which_fn("podman") or not which_fn("docker") else "docker"
    return cfg


def run_interactive_wizard(
    base: ClusterConfig | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
    which_fn: Callable[[str], str | None] = shutil.which,
    manifest: CertifiedEnvironmentManifest | None = None,
) -> ClusterConfig:
    """Interactive setup wizard guiding all 2x DGX Spark settings with recommended defaults & tradeoffs."""
    cfg = detect_smart_defaults(base, which_fn=which_fn)
    active_manifest = _try_load_manifest(manifest)

    out.write("\n=== DeepSeek-V4.1-Flash-1214 (2x DGX Spark) Setup Wizard ===\n")
    out.write("Press Enter to accept recommended defaults. No host settings are modified by this wizard.\n\n")

    out.write("[1/5] Cluster & Dual-Rail 200 GbE RoCEv2 Networking\n")
    cfg.ssh_user = _prompt_text("SSH username on worker Spark", cfg.ssh_user, input_fn=input_fn, out=out)
    cfg.master_addr = _prompt_text("Head Spark RoCE IPv4 (MASTER_ADDR)", cfg.master_addr, input_fn=input_fn, out=out)
    cfg.worker_addr = _prompt_text("Worker Spark RoCE IPv4 (WORKER_ADDR)", cfg.worker_addr, input_fn=input_fn, out=out)
    cfg.socket_ifname = _prompt_text("RoCE socket interface (SOCKET_IFNAME)", cfg.socket_ifname, input_fn=input_fn, out=out)
    cfg.rdma_hcas = _prompt_text("Dual-rail ConnectX-7 HCAs (RDMA_HCAS)", cfg.rdma_hcas, input_fn=input_fn, out=out)
    cfg.rdma_gid_index = _prompt_int(
        "RoCEv2 GID index (RDMA_GID_INDEX)", cfg.rdma_gid_index, min_val=0, max_val=15, input_fn=input_fn, out=out
    )

    out.write("\n[2/5] Container Runtime (Podman default, Docker optional)\n")
    _write_tradeoff_hint(out, active_manifest, "container_runtime")
    cfg.container_runtime = _prompt_choice(
        "Container runtime", VALID_RUNTIMES, cfg.container_runtime, input_fn=input_fn, out=out
    )
    if cfg.container_runtime in ("podman", "auto"):
        cfg.cdi_gpu_device = _prompt_text(
            "Podman CDI GPU device", cfg.cdi_gpu_device, input_fn=input_fn, out=out
        )
    cfg.image = _prompt_text("TensorFold container image tag", cfg.image, input_fn=input_fn, out=out)

    out.write("\n[3/5] Model Weights, Official Engram Shards (47-48), & Storage\n")
    profile_choices = tuple(WEIGHT_PROFILES.keys())
    cfg.weight_profile = _prompt_choice(
        "Weight profile", profile_choices, cfg.weight_profile, input_fn=input_fn, out=out
    )
    spec = WEIGHT_PROFILES[cfg.weight_profile]
    cfg.mode = spec.mode
    cfg.env_profile = spec.env_profile

    cfg.hf_weights_repo = _prompt_text(
        "Quantized weights HuggingFace repo ID",
        cfg.hf_weights_repo,
        input_fn=input_fn,
        out=out,
    )
    cfg.engram_repo = _prompt_text(
        "Official DeepSeek Engram HF repo ID (shards 47-48, ~189 GiB)",
        cfg.engram_repo,
        input_fn=input_fn,
        out=out,
    )
    default_root = str(Path(cfg.r0_model_dir).parent)
    model_root = _prompt_text("Base NVMe directory for models & spill", default_root, input_fn=input_fn, out=out)
    cfg.apply_model_root(model_root)

    out.write("\n[4/5] Serving Parameters (1M native ctx, 4.19M KV pool, 3 GiB RAM cache, 128 GiB NVMe spill, lossless MoE)\n")
    _write_tradeoff_hint(out, active_manifest, "kv_pool_tokens")
    _write_tradeoff_hint(out, active_manifest, "prompt_cache_gib")
    _write_tradeoff_hint(out, active_manifest, "nvme_spill_gib")
    _write_tradeoff_hint(out, active_manifest, "spill_min_free_gib")
    cfg.host = _prompt_text("API bind address", cfg.host, input_fn=input_fn, out=out)
    cfg.port = _prompt_int("API port", cfg.port, min_val=1, max_val=65535, input_fn=input_fn, out=out)
    cfg.context_tokens = _prompt_int(
        "Native context window (tokens)", cfg.context_tokens, min_val=4096, input_fn=input_fn, out=out
    )
    cfg.kv_pool_tokens = _prompt_int(
        "KV cache pool (tokens, >= context)",
        max(cfg.kv_pool_tokens, cfg.context_tokens),
        min_val=cfg.context_tokens,
        input_fn=input_fn,
        out=out,
    )
    cfg.prompt_cache_gib = _prompt_int(
        "RAM prompt prefix cache (GiB)", cfg.prompt_cache_gib, min_val=0, max_val=32, input_fn=input_fn, out=out
    )
    cfg.nvme_spill_gib = _prompt_int(
        "NVMe Spill chunk-slab tier (GiB; 128 default for 1 TB, 512 recommended on 4 TB Sparks, 0 to disable)",
        cfg.nvme_spill_gib,
        min_val=0,
        max_val=2048,
        input_fn=input_fn,
        out=out,
    )
    if cfg.nvme_spill_gib > MAX_LEGACY_POSIX_SPILL_GIB or cfg.spill_min_free_gib is not None:
        suggested_free = (
            cfg.spill_min_free_gib
            if cfg.spill_min_free_gib is not None
            else (RECOMMENDED_SPILL_MIN_FREE_GIB if cfg.nvme_spill_gib > MAX_LEGACY_POSIX_SPILL_GIB else None)
        )
        cfg.spill_min_free_gib = _prompt_optional_int(
            f"NVMe spill min-free floor GiB (SPILL_MIN_FREE_GIB; engine default {ENGINE_DEFAULT_SPILL_MIN_FREE_GIB}, 100 recommended for 512 GiB)",
            suggested_free,
            min_val=0,
            max_val=4096,
            input_fn=input_fn,
            out=out,
        )
    cfg.moe_top_p = 1.0

    out.write("\n[5/5] Optional Experimental Features\n")
    _write_tradeoff_hint(out, active_manifest, "experimental_looping")
    out.write("  Adaptive 3-depth looping (D = 1 / 2 / 3) trades decode speed for deeper reasoning passes.\n")
    out.write(f"  Uses native 1214 adapter ({HF_OPTIONAL_ADAPTER_SUBDIR}); NEVER load 1017 adapters.\n")
    cfg.experimental_looping = _prompt_yes_no(
        "Enable experimental adaptive 3-depth looping (D = 1 / 2 / 3)?",
        cfg.experimental_looping,
        input_fn=input_fn,
        out=out,
    )
    if cfg.experimental_looping:
        depth_str = _prompt_choice(
            "Target looping depth D",
            tuple(str(d) for d in VALID_LOOP_DEPTHS),
            str(cfg.loop_depth if cfg.loop_depth in (2, 3) else 2),
            input_fn=input_fn,
            out=out,
        )
        cfg.loop_depth = int(depth_str)
        if cfg.loop_depth >= 2:
            cfg.loop_mode = _prompt_choice(
                "Loop activation mode",
                ("auto", "always"),
                cfg.loop_mode if cfg.loop_mode in ("auto", "always") else "auto",
                input_fn=input_fn,
                out=out,
            )
            default_adapter = cfg.loop_adapter_dir or f"{model_root.rstrip('/')}/sushi-dsv41-loop-v1"
            cfg.loop_adapter_dir = _prompt_text(
                "Native 1214 loop adapter directory (must exist on both Sparks)",
                default_adapter,
                input_fn=input_fn,
                out=out,
            )
            if cfg.loop_depth == 3:
                cfg.loop_tree3 = _prompt_yes_no(
                    "Enable D=3 tree speculation (TF_DS_R63B_TREE3=1 with isolated per-pass SWA rings)?",
                    cfg.loop_tree3,
                    input_fn=input_fn,
                    out=out,
                )
        else:
            cfg.loop_mode = "off"
    else:
        cfg.loop_mode = "off"
        cfg.loop_depth = 1

    cfg.enable_carveout = _prompt_yes_no(
        "Enable optional GB10 display-memory carveout (TF_CUDA_CARVEOUT=1, ~1.75 GiB)?",
        cfg.enable_carveout,
        input_fn=input_fn,
        out=out,
    )

    errors = cfg.validate()
    if errors:
        raise ValueError("Configuration validation failed:\n- " + "\n- ".join(errors))
    return cfg


def _shell_agnostic_verify_pack_argv(weights_pack_dir: str) -> list[str]:
    """Return an argv valid verbatim in bash, zsh, and fish (no subshell parens, no $() expansion)."""
    return [
        "sh",
        "-c",
        'cd "$1" && sha256sum --check SHA256SUMS.txt',
        "sh",
        weights_pack_dir,
    ]


def _shell_agnostic_verify_engram_head_argv(engram_dir: str) -> list[str]:
    return [
        "sh",
        "-c",
        'cd "$1" && sha256sum model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json',
        "sh",
        engram_dir,
    ]


def _rsync_item_argv(src: str, dst: str, *, include_glob: str | None = None, verify_only: bool = False) -> list[str]:
    # Always pass -L (--copy-links) so Worker receives self-contained regular files, never dangling symlinks.
    argv = ["rsync", "-aHL"]
    if verify_only:
        argv.extend(["--checksum", "--dry-run", "--itemize-changes"])
    else:
        argv.append("--info=progress2")
    if include_glob:
        argv.extend(["--include", include_glob, "--exclude", "*"])
    argv.extend([src, dst])
    return argv


def build_download_plan(
    cfg: ClusterConfig,
    *,
    manifest: CertifiedEnvironmentManifest | None = None,
) -> dict[str, Any]:
    """Build shell-agnostic (bash/zsh/fish) zero-build download, verify & rank-1 sync plan."""
    active_manifest = _try_load_manifest(manifest)
    total_files = (
        int(active_manifest.weights.get("total_pack_files", HF_PACK_TOTAL_FILES))
        if active_manifest is not None
        else HF_PACK_TOTAL_FILES
    )
    hashed_files = (
        int(active_manifest.weights.get("hashed_payload_files", HF_PACK_HASHED_FILES))
        if active_manifest is not None
        else HF_PACK_HASHED_FILES
    )
    weights_pack_dir = str(Path(cfg.tffpw_dir).parent / "dsv41-1214-hf-pack")
    engram_files = [*OFFICIAL_ENGRAM_SHARDS, "model.safetensors.index.json"]
    is_placeholder_repo = cfg.hf_weights_repo.startswith("YOUR_ORG/") or "placeholder" in cfg.hf_weights_repo.lower()

    weights_cmd = [
        "hf",
        "download",
        cfg.hf_weights_repo,
        "--local-dir",
        weights_pack_dir,
    ]
    engram_cmd = [
        "hf",
        "download",
        cfg.engram_repo,
        *engram_files,
        "--local-dir",
        cfg.r0_engram_dir,
    ]
    verify_cmd = _shell_agnostic_verify_pack_argv(weights_pack_dir)
    verify_engram_head_cmd = _shell_agnostic_verify_engram_head_argv(cfg.r0_engram_dir)

    symlink_targets = [
        cfg.tffpw_dir,
        cfg.tfq3_tables_dir,
        cfg.r0_kit_dir,
        cfg.r0_model_dir,
        cfg.r0_rank_cache_dir,
    ]
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        symlink_targets.append(cfg.loop_adapter_dir)

    mkdir_dirs: list[str] = []
    for d in [
        *(str(Path(p).parent) for p in symlink_targets),
        cfg.r0_engram_dir,
        cfg.r0_spill_dir,
    ]:
        if d and d not in mkdir_dirs:
            mkdir_dirs.append(d)

    wire_argvs: list[list[str]] = [
        ["mkdir", "-p", *mkdir_dirs],
        ["ln", "-sfn", f"{weights_pack_dir}/tfpw", cfg.tffpw_dir],
        ["ln", "-sfn", f"{weights_pack_dir}/tables", cfg.tfq3_tables_dir],
        ["ln", "-sfn", f"{weights_pack_dir}/kit", cfg.r0_kit_dir],
        ["ln", "-sfn", f"{weights_pack_dir}/dense-overlay", cfg.r0_model_dir],
        ["ln", "-sfn", f"{weights_pack_dir}/rank-cache", cfg.r0_rank_cache_dir],
    ]
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        wire_argvs.append(["ln", "-sfn", f"{weights_pack_dir}/{HF_OPTIONAL_ADAPTER_SUBDIR}", cfg.loop_adapter_dir])
    wire_cmds = [posix_join(a) for a in wire_argvs]

    # Source Rank-1 sync directly from real files inside weights_pack_dir/<subdir>/ (plus rsync -aHL)
    # so Worker always receives self-contained regular files (never dangling symlinks) even with --skip-wire.
    r1_sync_items: list[dict[str, Any]] = [
        {
            "what": "Direct-FP8 rank-1 shards (tfpw/*rank1*.fp8.tffpw, 75.29 GiB)",
            "src": f"{weights_pack_dir}/tfpw/",
            "dst": f"{cfg.worker}:{cfg.tffpw_dir}/",
            "include_glob": "*rank1*.fp8.tffpw",
        },
        {
            "what": "Direct-FP8 LUT tables (pw_fp8_tables.bin + pw_v3_tables.bin)",
            "src": f"{weights_pack_dir}/tables/",
            "dst": f"{cfg.worker}:{cfg.tfq3_tables_dir}/",
        },
        {
            "what": f"Pre-built Rank-1 EXL3 cache ({RANK1_CACHE_GLOB}, 12.98 GiB; zero offline build)",
            "src": f"{weights_pack_dir}/rank-cache/",
            "dst": f"{cfg.worker}:{cfg.r1_rank_cache_dir}/",
            "required_files": [RANK1_CACHE_GLOB],
            "include_glob": RANK1_CACHE_GLOB,
        },
        {
            "what": f"Dense overlay + vision weights ({DENSE_OVERLAY_VISION_SHARD} + config/tokenizer/encoding, ~994 MiB)",
            "src": f"{weights_pack_dir}/dense-overlay/",
            "dst": f"{cfg.worker}:{cfg.r1_model_dir}/",
            "required_files": [
                "config.json",
                "model.safetensors.index.json",
                "quantization_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                DENSE_OVERLAY_VISION_SHARD,
            ],
        },
        {
            "what": "Vision, RoPE & AOT kernel kit (~636 MiB)",
            "src": f"{weights_pack_dir}/kit/",
            "dst": f"{cfg.worker}:{cfg.r1_kit_dir}/",
        },
        {
            "what": f"Official Engram shards 47-48 (~189.1 GiB from {DEFAULT_OFFICIAL_ENGRAM_REPO})",
            "src": f"{cfg.r0_engram_dir}/",
            "dst": f"{cfg.worker}:{cfg.r1_engram_dir}/",
            "required_files": list(OFFICIAL_ENGRAM_SHARDS),
        },
    ]
    if cfg.litetree_path:
        r1_sync_items.append(
            {
                "what": f"Optional LiteTree-DSpark rescorer ({HF_OPTIONAL_LITETREE_FILE}, 457.7 KiB)",
                "src": cfg.litetree_path,
                "dst": f"{cfg.worker}:{cfg.litetree_path}",
            }
        )
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        default_wired_adapter = str(Path(cfg.tffpw_dir).parent / "sushi-dsv41-loop-v1")
        adapter_src = (
            f"{weights_pack_dir}/{HF_OPTIONAL_ADAPTER_SUBDIR}/"
            if cfg.loop_adapter_dir.rstrip("/") == default_wired_adapter.rstrip("/")
            else f"{cfg.loop_adapter_dir.rstrip('/')}/"
        )
        r1_sync_items.append(
            {
                "what": f"Optional native 1214 loop adapter ({HF_OPTIONAL_ADAPTER_SUBDIR}, ~135 MiB)",
                "src": adapter_src,
                "dst": f"{cfg.worker}:{cfg.loop_adapter_dir}/",
            }
        )

    for item in r1_sync_items:
        inc = item.get("include_glob")
        item["rsync_argv"] = _rsync_item_argv(item["src"], item["dst"], include_glob=inc, verify_only=False)
        item["rsync_command"] = posix_join(item["rsync_argv"])
        item["verify_argv"] = _rsync_item_argv(item["src"], item["dst"], include_glob=inc, verify_only=True)
        item["verify_command"] = posix_join(item["verify_argv"])

    worker_mkdir_dirs: list[str] = []
    for p in (
        cfg.tffpw_dir,
        cfg.tfq3_tables_dir,
        cfg.r1_rank_cache_dir,
        cfg.r1_model_dir,
        cfg.r1_kit_dir,
        cfg.r1_engram_dir,
        cfg.r1_spill_dir,
    ):
        if p and p not in worker_mkdir_dirs:
            worker_mkdir_dirs.append(p)
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        worker_mkdir_dirs.append(cfg.loop_adapter_dir)
    if cfg.litetree_path:
        lt_parent = str(Path(cfg.litetree_path).parent)
        if lt_parent and lt_parent not in worker_mkdir_dirs:
            worker_mkdir_dirs.append(lt_parent)

    worker_prep_stdin: str | None = None
    try:
        worker_prep_argv = build_ssh_raw_argv(cfg.worker, ["mkdir", "-p", *worker_mkdir_dirs])
        worker_prep_cmd = posix_join(worker_prep_argv)
    except ValueError:
        worker_prep_argv = build_ssh_argv(cfg.worker)
        worker_prep_stdin = build_posix_exec_script(["mkdir", "-p", *worker_mkdir_dirs])
        worker_prep_cmd = (
            f"sh -c 'printf %s \"$2\" | ssh -o BatchMode=yes -T -- \"$1\" /bin/sh' "
            f"sh {posix_quote(cfg.worker)} {posix_quote(worker_prep_stdin)}"
        )

    try:
        verify_engram_worker_argv = build_ssh_raw_argv(
            cfg.worker,
            [
                "sha256sum",
                f"{cfg.r1_engram_dir.rstrip('/')}/model-00047-of-00048.safetensors",
                f"{cfg.r1_engram_dir.rstrip('/')}/model-00048-of-00048.safetensors",
                f"{cfg.r1_engram_dir.rstrip('/')}/model.safetensors.index.json",
            ],
        )
        verify_engram_worker_cmd = posix_join(verify_engram_worker_argv)
    except ValueError:
        verify_engram_worker_cmd = ""

    return {
        "weight_profile": cfg.weight_profile,
        "hf_weights_repo": cfg.hf_weights_repo,
        "hf_repo_is_placeholder": is_placeholder_repo,
        "hf_pack_total_files": total_files,
        "hf_pack_hashed_files": hashed_files,
        "hf_package_subdirs": list(HF_PACKAGE_SUBDIRS),
        "optional_adapter_subdir": HF_OPTIONAL_ADAPTER_SUBDIR,
        "optional_litetree_file": HF_OPTIONAL_LITETREE_FILE,
        "engram_repo": cfg.engram_repo,
        "engram_shards": list(OFFICIAL_ENGRAM_SHARDS),
        "weights_pack_dir": weights_pack_dir,
        "shell_compatible": ["bash", "zsh", "fish"],
        "commands": {
            "download_quantized_pack": posix_join(weights_cmd),
            "verify_checksums": posix_join(verify_cmd),
            "download_official_engram": posix_join(engram_cmd),
            "verify_engram_head": posix_join(verify_engram_head_cmd),
            "verify_engram_worker": verify_engram_worker_cmd,
            "wire_directories": wire_cmds,
            "prepare_worker_dirs": worker_prep_cmd,
            "verify_rank1_checksums": [item["verify_command"] for item in r1_sync_items],
        },
        "argvs": {
            "download_quantized_pack": weights_cmd,
            "verify_checksums": verify_cmd,
            "download_official_engram": engram_cmd,
            "wire_directories": wire_argvs,
            "prepare_worker_dirs": worker_prep_argv,
            "prepare_worker_dirs_stdin": worker_prep_stdin,
        },
        "rank1_sync": r1_sync_items,
        "notes": [
            "All printed commands are 100% shell-agnostic and run verbatim in bash, zsh, and fish.",
            (
                f"Ensure the base model directory ({Path(cfg.tffpw_dir).parent}) exists and is writable by your user on BOTH Sparks "
                "(e.g., `sudo mkdir -p /srv/models` and `sudo chown $USER /srv/models`), or pass a user-writable `--model-root`."
            ),
            "Authenticate HuggingFace via `HF_TOKEN` env var or `hf auth login` — never pass tokens on CLI flags.",
            (
                "Zero offline rank-cache build needed: `rank-cache/` ships pre-built TP2 caches "
                f"({RANK0_CACHE_GLOB} and {RANK1_CACHE_GLOB}) alongside `dense-overlay/` ({DENSE_OVERLAY_VISION_SHARD})."
            ),
            f"Verify the downloaded pack with `SHA256SUMS.txt` ({hashed_files}/{hashed_files} hashed payload files; {total_files} total bundled files).",
            "Engram shards 47-48 (~189.1 GiB) are fetched directly from official deepseek-ai/DeepSeek-V4.1-Flash-1214.",
            "Worker rsync sources real files from dsv41-1214-hf-pack/ with `-aHL` (dereferencing symlinks so Worker never receives dangling links) and verifies via `--checksum --dry-run --itemize-changes` (empty output = byte-identical to verified Head); compare Head vs Worker Engram SHA-256 digests.",
            "Optional Head space reclaim (~88.3 GiB): once Worker checksums pass, you may remove Rank-1-only files from Head (`tfpw/*rank1*.fp8.tffpw` and `rank-cache/rank1of2-*.bin`).",
            f"Optional adapters live under `{HF_OPTIONAL_LITETREE_FILE}` and `{HF_OPTIONAL_ADAPTER_SUBDIR}` inside the pack.",
        ],
    }


def execute_download_plan(
    cfg: ClusterConfig,
    runner: CommandRunner,
    *,
    dry_run: bool = False,
    skip_engram: bool = False,
    skip_verify: bool = False,
    skip_wire: bool = False,
    sync_worker: bool = False,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    """Execute (or dry-run) the HuggingFace download, SHA-256 verify, wire, and optional Rank-1 sync steps."""
    plan = build_download_plan(cfg)
    if plan["hf_repo_is_placeholder"]:
        err.write(
            f"Refusing to fetch placeholder HF weights repo '{cfg.hf_weights_repo}'. "
            "Pass --hf-repo <org/repo> or update HF_WEIGHTS_REPO.\n"
        )
        return EXIT_FAIL

    steps: list[tuple[str, list[str], str | None, float]] = [
        ("Download quantized weight pack", plan["argvs"]["download_quantized_pack"], None, 14400.0),
    ]
    if not skip_verify:
        steps.append(
            (
                f"Verify SHA256SUMS.txt ({plan['hf_pack_hashed_files']}/{plan['hf_pack_hashed_files']})",
                plan["argvs"]["verify_checksums"],
                None,
                3600.0,
            )
        )
    if not skip_engram:
        steps.append(("Download official Engram shards 47-48", plan["argvs"]["download_official_engram"], None, 14400.0))
    if not skip_wire:
        for idx, wire_argv in enumerate(plan["argvs"]["wire_directories"], start=1):
            steps.append((f"Wire head directory ({idx}/{len(plan['argvs']['wire_directories'])})", wire_argv, None, 60.0))
    if sync_worker:
        steps.append(
            (
                "Prepare worker directories",
                plan["argvs"]["prepare_worker_dirs"],
                plan["argvs"].get("prepare_worker_dirs_stdin"),
                60.0,
            )
        )
        for item in plan["rank1_sync"]:
            steps.append((f"Sync Rank 1: {item['what']}", item["rsync_argv"], None, 14400.0))
        if not skip_verify:
            for item in plan["rank1_sync"]:
                steps.append((f"Verify Rank 1 checksums: {item['what']}", item["verify_argv"], None, 3600.0))

    if dry_run:
        out.write(format_download_plan(plan) + "\n")
        return EXIT_OK

    for label, argv, stdin_text, timeout in steps:
        out.write(f"[spark-setup] {label}...\n")
        res = runner.run(argv, stdin_text=stdin_text, timeout=timeout)
        if res.stdout:
            out.write(res.stdout)
        if res.stderr:
            err.write(res.stderr)
        if res.returncode != 0:
            err.write(f"[spark-setup] ERROR: '{label}' failed with exit code {res.returncode}.\n")
            if argv and argv[0] == "hf" and res.returncode == 127:
                err.write("  hint: install `huggingface_hub >= 0.34` (`pip install -U 'huggingface_hub>=0.34'`).\n")
            return EXIT_FAIL
        if "--itemize-changes" in argv and res.stdout.strip():
            err.write(f"[spark-setup] ERROR: Rank-1 checksum verification detected drift for '{label}'.\n")
            return EXIT_FAIL

    out.write("[spark-setup] Fetch and verification completed successfully.\n")
    return EXIT_OK


def format_download_plan(plan: dict[str, Any]) -> str:
    """Format download plan as crisp, shell-agnostic (bash/zsh/fish) copy-pasteable guidance."""
    hashed = plan.get("hf_pack_hashed_files", HF_PACK_HASHED_FILES)
    total = plan.get("hf_pack_total_files", HF_PACK_TOTAL_FILES)
    lines = [
        f"Download & Staging Plan (profile={plan['weight_profile']}, shell-agnostic: bash/zsh/fish)",
        "=" * 78,
    ]
    if plan["hf_repo_is_placeholder"]:
        lines.append(
            f"NOTE: HF weights repo '{plan['hf_weights_repo']}' is a placeholder; "
            "override via `--hf-repo <org/repo>`."
        )
    cmds = plan["commands"]
    lines.extend(
        [
            "",
            f"1. Download plug-and-play weight pack ({total} files / {hashed} hashed payload):",
            f"   {cmds['download_quantized_pack']}",
            "",
            f"2. Verify SHA-256 checksums ({hashed}/{hashed} files; bash/zsh/fish compatible):",
            f"   {cmds['verify_checksums']}",
            "",
            f"3. Download official Engram shards 47-48 (~189.1 GiB from {plan['engram_repo']}):",
            f"   {cmds['download_official_engram']}",
            "",
            "4. Wire head (Rank 0) directories (zero offline rank-cache build required):",
            *[f"   {c}" for c in cmds["wire_directories"]],
            "",
            "5. Prepare worker directories and sync Rank 1 artifacts over 200G RoCE link:",
            f"   {cmds['prepare_worker_dirs']}",
        ]
    )
    for item in plan["rank1_sync"]:
        lines.append(f"   # {item['what']}")
        lines.append(f"   {item['rsync_command']}")
    lines.extend(
        [
            "",
            "6. Verify Rank 1 copies (empty rsync --checksum diff = byte-identical to Head):",
            *[f"   {c}" for c in cmds["verify_rank1_checksums"]],
            "   # Compare Engram shard SHA-256 digests between Head and Worker:",
            f"   {cmds['verify_engram_head']}",
        ]
    )
    if cmds.get("verify_engram_worker"):
        lines.append(f"   {cmds['verify_engram_worker']}")
    lines.append("")
    lines.append("Notes:")
    for note in plan["notes"]:
        lines.append(f"  * {note}")
    return "\n".join(lines)


def format_config_summary(cfg: ClusterConfig) -> str:
    """Concise human summary of ClusterConfig."""
    loop_desc = (
        f"EXPERIMENTAL ON (mode={cfg.loop_mode}, D={cfg.loop_depth}, auto_only={cfg.loop_auto_only}, "
        f"think_only={cfg.loop_think_only}, min_think={cfg.loop_min_think_tokens}, tree3={cfg.loop_tree3}, "
        f"adapter={cfg.loop_adapter_dir})"
        if cfg.experimental_looping and cfg.loop_depth >= 2
        else "OFF (D=1 standard)"
    )
    min_free_desc = (
        f"{cfg.spill_min_free_gib} GiB"
        if cfg.spill_min_free_gib is not None
        else f"engine-default ({ENGINE_DEFAULT_SPILL_MIN_FREE_GIB} GiB)"
    )
    rep_desc = (
        f"ON (min_tok={cfg.tf_ds_rep_guard_min_tokens}, min_reps={cfg.tf_ds_rep_guard_min_reps})"
        if cfg.tf_ds_rep_guard
        else "OFF"
    )
    lines = [
        "Configuration Summary:",
        f"  Cluster   : head={cfg.master_addr}, worker={cfg.worker}, iface={cfg.socket_ifname}, hcas={cfg.rdma_hcas}, GID={cfg.rdma_gid_index}",
        f"  Runtime   : {cfg.container_runtime} (cmd={cfg.container_cmd or 'default'}; image={cfg.image})",
        f"  Profile   : {cfg.weight_profile} (mode={cfg.mode}, env={cfg.env_profile}, HF={cfg.hf_weights_repo})",
        f"  Engram    : {cfg.engram_repo} (shards 47-48 -> {cfg.r0_engram_dir})",
        f"  Serving   : {format_http_url(cfg.host, cfg.port, '/v1')} (model={cfg.served_name})",
        (
            f"  Memory    : ctx={cfg.context_tokens:,} tok, kv_pool={cfg.kv_pool_tokens:,} tok, "
            f"ram_cache={cfg.prompt_cache_gib} GiB (grid={cfg.prompt_cache_grid}, dc={int(cfg.decode_cache_commit)}), "
            f"slab_headroom={cfg.slab_init_headroom:,}, nvme_spill={cfg.nvme_spill_gib} GiB "
            f"(min_tok={cfg.spill_min_tokens}, min_free={min_free_desc}), moe_top_p={cfg.moe_top_p}"
        ),
        f"  Guards    : rep_guard={rep_desc}, dsml_hold={cfg.tf_server_dsml_hold_max_bytes}B, sse_keepalive={cfg.tf_server_sse_data_keepalive_s}s",
        f"  LiteTree  : {cfg.litetree_path or 'OFF (opt-in via LITETREE_PATH)'}",
        f"  Looping   : {loop_desc}",
        f"  Carveout  : {'ON (' + cfg.drm_card + ', ' + str(cfg.carveout_mib) + ' MiB)' if cfg.enable_carveout else 'OFF'}",
    ]
    if cfg.env_overrides:
        lines.append(f"  Overrides : {len(cfg.env_overrides)} extra env override(s): {', '.join(sorted(cfg.env_overrides))}")
    return "\n".join(lines)


def format_download_plan_json(plan: dict[str, Any]) -> str:
    return json.dumps(plan, indent=2)
