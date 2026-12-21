"""Interactive & non-interactive setup wizard and HuggingFace staging plan builder."""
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
    HF_OPTIONAL_ADAPTER_SUBDIR,
    HF_OPTIONAL_LITETREE_FILE,
    HF_PACKAGE_SUBDIRS,
    OFFICIAL_ENGRAM_SHARDS,
    RANK0_CACHE_GLOB,
    RANK1_CACHE_GLOB,
    VALID_LOOP_DEPTHS,
    VALID_RUNTIMES,
    WEIGHT_PROFILES,
)
from .ssh import posix_quote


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
) -> ClusterConfig:
    """Interactive setup wizard guiding all 2x DGX Spark settings with sane defaults."""
    cfg = detect_smart_defaults(base, which_fn=which_fn)

    out.write("\n=== DeepSeek-V4.1-Flash-1214 (2x DGX Spark) Setup Wizard ===\n")
    out.write("Press Enter to accept defaults. No host settings are modified by this wizard.\n\n")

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

    out.write("\n[4/5] Serving Parameters (1M native ctx, 1.5M KV pool, 4 GiB RAM cache, 128 GiB NVMe spill, lossless MoE)\n")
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
    cfg.moe_top_p = 1.0

    out.write("\n[5/5] Optional Experimental Features\n")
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
        "Enable optional spark-attic GB10 display memory carveout (TF_CUDA_CARVEOUT=1, ~1.75 GiB)?",
        cfg.enable_carveout,
        input_fn=input_fn,
        out=out,
    )

    errors = cfg.validate()
    if errors:
        raise ValueError("Configuration validation failed:\n- " + "\n- ".join(errors))
    return cfg


def build_download_plan(cfg: ClusterConfig) -> dict[str, Any]:
    """Build zero-build download & rank-1 sync commands matching live HF plug-and-play layout."""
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
    verify_cmd = [
        "sha256sum",
        "--check",
        f"{weights_pack_dir}/SHA256SUMS.txt",
    ]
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

    wire_cmds = [
        f"mkdir -p {' '.join(posix_quote(d) for d in mkdir_dirs)}",
        f"ln -sfn {posix_quote(weights_pack_dir + '/tfpw')} {posix_quote(cfg.tffpw_dir)}",
        f"ln -sfn {posix_quote(weights_pack_dir + '/tables')} {posix_quote(cfg.tfq3_tables_dir)}",
        f"ln -sfn {posix_quote(weights_pack_dir + '/kit')} {posix_quote(cfg.r0_kit_dir)}",
        f"ln -sfn {posix_quote(weights_pack_dir + '/dense-overlay')} {posix_quote(cfg.r0_model_dir)}",
        f"ln -sfn {posix_quote(weights_pack_dir + '/rank-cache')} {posix_quote(cfg.r0_rank_cache_dir)}",
    ]
    if cfg.experimental_looping and cfg.loop_depth >= 2 and cfg.loop_adapter_dir:
        wire_cmds.append(
            f"ln -sfn {posix_quote(weights_pack_dir + '/' + HF_OPTIONAL_ADAPTER_SUBDIR)} "
            f"{posix_quote(cfg.loop_adapter_dir)}"
        )

    r1_sync_items = [
        {
            "what": "Direct-FP8 rank-1 shards (tfpw/*rank1*.fp8.tffpw, 75.29 GiB)",
            "src": f"{cfg.tffpw_dir}/",
            "dst": f"{cfg.worker}:{cfg.tffpw_dir}/",
        },
        {
            "what": "Direct-FP8 LUT tables (pw_fp8_tables.bin + pw_v3_tables.bin)",
            "src": f"{cfg.tfq3_tables_dir}/",
            "dst": f"{cfg.worker}:{cfg.tfq3_tables_dir}/",
        },
        {
            "what": f"Pre-built Rank-1 EXL3 cache ({RANK1_CACHE_GLOB}, 12.98 GiB; zero offline build)",
            "src": f"{cfg.r0_rank_cache_dir}/",
            "dst": f"{cfg.worker}:{cfg.r1_rank_cache_dir}/",
            "required_files": [RANK1_CACHE_GLOB],
        },
        {
            "what": f"Dense overlay + vision weights ({DENSE_OVERLAY_VISION_SHARD} + config/tokenizer/encoding, ~994 MiB)",
            "src": f"{cfg.r0_model_dir}/",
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
            "src": f"{cfg.r0_kit_dir}/",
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
        r1_sync_items.append(
            {
                "what": f"Optional native 1214 loop adapter ({HF_OPTIONAL_ADAPTER_SUBDIR}, ~135 MiB)",
                "src": f"{cfg.loop_adapter_dir}/",
                "dst": f"{cfg.worker}:{cfg.loop_adapter_dir}/",
            }
        )

    return {
        "weight_profile": cfg.weight_profile,
        "hf_weights_repo": cfg.hf_weights_repo,
        "hf_repo_is_placeholder": is_placeholder_repo,
        "hf_package_subdirs": list(HF_PACKAGE_SUBDIRS),
        "optional_adapter_subdir": HF_OPTIONAL_ADAPTER_SUBDIR,
        "optional_litetree_file": HF_OPTIONAL_LITETREE_FILE,
        "engram_repo": cfg.engram_repo,
        "engram_shards": list(OFFICIAL_ENGRAM_SHARDS),
        "weights_pack_dir": weights_pack_dir,
        "commands": {
            "download_quantized_pack": " ".join(posix_quote(a) for a in weights_cmd),
            "verify_checksums": " ".join(posix_quote(a) for a in verify_cmd),
            "download_official_engram": " ".join(posix_quote(a) for a in engram_cmd),
            "wire_directories": wire_cmds,
        },
        "rank1_sync": r1_sync_items,
        "notes": [
            "Authenticate HuggingFace via `HF_TOKEN` env var or `hf auth login` — never pass tokens on CLI flags.",
            (
                "Zero offline rank-cache build needed: `rank-cache/` ships pre-built TP2 caches "
                f"({RANK0_CACHE_GLOB} and {RANK1_CACHE_GLOB}) alongside `dense-overlay/` ({DENSE_OVERLAY_VISION_SHARD})."
            ),
            "Verify the downloaded pack with top-level `sha256sum --check SHA256SUMS.txt` (336/336 files).",
            "Engram shards 47-48 (~189.1 GiB) are fetched directly from official deepseek-ai/DeepSeek-V4.1-Flash-1214.",
            f"Optional adapters live under `{HF_OPTIONAL_LITETREE_FILE}` and `{HF_OPTIONAL_ADAPTER_SUBDIR}` inside the pack.",
        ],
    }


def format_download_plan(plan: dict[str, Any]) -> str:
    """Format download plan as crisp, copy-pasteable shell guidance."""
    lines = [
        f"Download & Staging Plan (profile={plan['weight_profile']})",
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
            "1. Download plug-and-play weight pack (tables/, kit/, dense-overlay/, rank-cache/, tfpw/, adapters/):",
            f"   {cmds['download_quantized_pack']}",
            "",
            "2. Verify SHA-256 checksums (336/336 files):",
            f"   (cd {posix_quote(plan['weights_pack_dir'])} && sha256sum --check SHA256SUMS.txt)",
            "",
            f"3. Download official Engram shards 47-48 (~189.1 GiB from {plan['engram_repo']}):",
            f"   {cmds['download_official_engram']}",
            "",
            "4. Wire head (Rank 0) directories (zero offline rank-cache build required):",
            *[f"   {c}" for c in cmds["wire_directories"]],
            "",
            "5. Sync Rank 1 artifacts to worker Spark over 200G RoCE link:",
        ]
    )
    for item in plan["rank1_sync"]:
        lines.append(f"   - {item['what']}: {item['src']} -> {item['dst']}")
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
    return "\n".join(
        [
            "Configuration Summary:",
            f"  Cluster   : head={cfg.master_addr}, worker={cfg.worker}, iface={cfg.socket_ifname}, hcas={cfg.rdma_hcas}, GID={cfg.rdma_gid_index}",
            f"  Runtime   : {cfg.container_runtime} (default Podman; image={cfg.image})",
            f"  Profile   : {cfg.weight_profile} (mode={cfg.mode}, HF={cfg.hf_weights_repo})",
            f"  Engram    : {cfg.engram_repo} (shards 47-48 -> {cfg.r0_engram_dir})",
            f"  Serving   : http://{cfg.host}:{cfg.port}/v1 (model={cfg.served_name})",
            (
                f"  Memory    : ctx={cfg.context_tokens:,} tok, kv_pool={cfg.kv_pool_tokens:,} tok, "
                f"ram_cache={cfg.prompt_cache_gib} GiB (grid={cfg.prompt_cache_grid}, dc={int(cfg.decode_cache_commit)}), "
                f"slab_headroom={cfg.slab_init_headroom:,}, nvme_spill={cfg.nvme_spill_gib} GiB (min_tok={cfg.spill_min_tokens}), "
                f"moe_top_p={cfg.moe_top_p}"
            ),
            f"  LiteTree  : {cfg.litetree_path or 'OFF (opt-in via LITETREE_PATH)'}",
            f"  Looping   : {loop_desc}",
            f"  Carveout  : {'ON (' + cfg.drm_card + ', ' + str(cfg.carveout_mib) + ' MiB)' if cfg.enable_carveout else 'OFF'}",
        ]
    )


def format_download_plan_json(plan: dict[str, Any]) -> str:
    return json.dumps(plan, indent=2)
